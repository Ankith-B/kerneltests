# Verification

## Exact-parity methodology

Each port reproduces its reference's random-number protocol (`numpy.random.RandomState(seed)`, with the same draw order and shapes) and its floating-point evaluation order. The reference weights code is reused verbatim in `kt/_common.py`. Vectorised steps (bisection, quantile lookup, shared Stein-kernel terms) were checked to leave the results unchanged.

Parity scripts run the reference packages (`mmdagg/np.py`, `ksdagg/np.py`) and `kt` on the same inputs and compare decisions, statistics, quantiles, p-values and thresholds (relative tolerance 1e-10; in practice the values are identical):

- **MMDAgg**: all 19 kernel options × 4 weightings × 2 bandwidth counts (even and odd), using both the wild-bootstrap (`m == n`) and permutation (`m != n`) paths, under the null and under alternatives.
- **KSDAgg**: sample sizes 40/80/150, dimensions 1/2/5, all weightings, automatic and user-supplied bandwidths, and wild-bootstrap and parametric modes.

The unit test suite (`tests/`) also checks power, Type I error control under the null, determinism, and validation.

## Re-run on pinned references (December 2026)

All parity scripts were re-run against pinned reference commits (`experiments/parity/REFERENCES.md`) with logs committed
in `experiments/parity/` and summarised, with the numbers quoted from the logs, in `experiments/parity/SUMMARY.md`:
MMDAgg with `fast=False`: 152 of 152 cases bit-identical (maximum difference 0); 24 further MMDAgg cases, 30 KSDAgg
cases and 80 AggInc cases with no mismatch at relative tolerance 1e-10; MMD-FUSE with shared permutations: 40 cases, maximum
relative difference 1.3e-10; JAX backend vs NumPy: 152 cases, maximum 1.3e-11; default fast path vs reference: 40 of 40
identical decisions, statistics within 1.6e-12. Reproduce with `bash experiments/parity/run_all.sh`.

## Reference bugs found

1. **MMDAgg reported duplicated p-values.** With `kernel="laplace_gaussian"`, the loop that writes the per-kernel results in `mmdagg/np.py` (line 352) reads `p_vals[i]` (the bandwidth index) instead of `p_vals[idx]` (the global index). As a result, the Gaussian entries report the Laplace p-values. The rejection decision itself is unaffected. `kt` reports the correct p-values, and `tests/test_mmdagg.py::test_pvalues_reported_per_kernel` guards the fix.
2. **KSDAgg internal AssertionError.** The reference computes the rejection both as `p-value <= threshold` and as `KSD > quantile`, then asserts the two agree. Mathematically they are equivalent, but floating-point rounding can make them disagree, and the reference then raises `AssertionError`. `kt` uses only the quantile rule. On the cases where the reference fails, `kt` matches the decision the reference's quantile rule gives once the assertion is bypassed.

3. **AggInc: `warnings` never imported.** Non-default `number_bandwidths` (hsic) or `hsic_collection_parameters` (mmd/ksd) raise `NameError`. Guarded by the warnings test in `tests/test_agginc.py`.
4. **AggInc: HSIC bandwidth check tests `bandwidths[0]` twice**, so an empty second list is not rejected. Guarded by `tests/test_bandwidth_validation.py`.
5. **AggInc: `batch_size="auto"` allocates everything at once** (about 9 GB at n=2000, d=10 in the author's run). `kt` caps batches at about 256 MB. No dedicated regression test yet (as for defect 2).

The ports also replace the references' `assert` checks with `ValueError`. `ksdagg` accepts any 1-D array-like for `bandwidths`; the reference silently ignores inputs that are not ndarrays.
