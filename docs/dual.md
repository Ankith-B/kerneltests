# DUAL: learned, diverse kernels

`kt.two_sample(X, Y, method="mmddual")` and `kt.independence(X, Y, method="hsicdual")` implement **DUAL**
(Zhou, Tian, Peng, Lei, Schrab, Sutherland, Liu; *DUAL: Learning Diverse Kernels for Aggregated Two-sample
and Independence Testing*, NeurIPS 2025, [arXiv:2510.11140](https://arxiv.org/abs/2510.11140)).

## What the test does

1. **Split** each sample into a training and a testing part (`train_fraction`, default one half).
2. **Training part.** Take a pool of `c` kernels (Gaussian and Laplacian, several bandwidths each). Compute the
   per-kernel U-statistics `U` and the covariance matrix `Sigma` of the U-statistics under the null (second-order
   estimator, paper Eq. 3, with the null simulated by permuting the training data). Optionally (`learn=True`,
   needs JAX) tune the bandwidths by gradient ascent on `T = n^2 U' Sigma^-1 U` (Eq. 5), so that the kernels are
   individually strong and mutually diverse. Store `L = Sigma^-1/2` and the signs `F_train = sgn(L U)`.
3. **Testing part.** Compute `U` on the test data, keep only the components whose sign `sgn(L U)` agrees with
   `F_train` (*selection inference*), and calibrate `T = n^2 || F * L U ||^2` with a Rademacher wild bootstrap
   (Eqs. 9-11). The kernels and signs depend only on training data, so the level is controlled.

```python
import numpy as np, kt
rng = np.random.default_rng(0)
X = rng.standard_normal((400, 2)); Y = rng.standard_normal((400, 2)) * 1.3
res = kt.two_sample(X, Y, method="mmddual", learn=False)      # no JAX needed
res = kt.two_sample(X, Y, method="mmddual", learn=True)       # bandwidth learning, needs `pip install kerneltests[jax]`
print(res.reject, res.details["p_value"], res.details["selected"])
```

Fit once and test several times with `kt.dual.fit_mmddual` / `kt.dual.test_mmddual` (and the `hsicdual`
versions).

## What differs from the authors' code and paper

| Topic | Paper | Authors' package | `kt` |
|---|---|---|---|
| Covariance at test time | recomputed on test data (footnote 9) | training covariance reused | `covariance="train"` (default) or `"test"` |
| Null resample for `Sigma` | resample with replacement (Sec. 4) | random permutation of pooled data | permutation (HSIC: permute `Y`) |
| `Sigma` scale | `n^2 / C(n,2)^2` | `N^2 / C(N,2)^2` with `N = 2n` | paper's; changes `T` by a constant factor, but the ridge is not rescaled, so near-singular directions are weighted slightly differently |
| p-value / threshold | finite-sample quantile incl. observed (Eq. 10) | `#{T_b > T} / B` | paper's Eq. 10 |
| `sgn(0)` | `+1` | `0` (`torch.sign`) | `+1` |
| Bandwidth parameterisation | raw | raw | log-space, stays positive |
| Kernels | Gaussian, Laplacian, Mahalanobis, deep | same (package: Gaussian, Laplacian) | Gaussian, Laplacian, Mahalanobis (MMD-DUAL only); no deep kernels |
| Unequal sample sizes | - | not supported by the bootstrap | not supported (`ValueError`) |

`HSIC-DUAL` follows the paper's definitions only: its public package code was not available when this
module was written. In `kt`, the kernel pool for HSIC pairs the i-th bandwidth of the `X` grid with the i-th
bandwidth of the `Y` grid for each kernel type.

## Verification status

* Unit tests (`tests/test_dual.py`) check the vectorised U-statistic, `Sigma` and HSIC h-function against
  literal double-loop implementations of the paper's formulas, plus scale equivariance, the `c = 1`
  signal-to-noise identity, level, power and input validation.
* `check_dual_vs_reference.py` compares every intermediate quantity with the authors' package by feeding it
  the same random draws. **Status: run, all checks pass** (log: `experiments/parity/dual_parity.log`, reference commit `ba4aeff`). It checks four things: (A) the h-matrix and U agree with the reference's functions to ~1e-16 in float64; (B) Sigma agrees with Eq. 3 to ~7e-8 when the reference is fed float64 inputs (its default float32 pipeline agrees to 1e-4 to 6e-4 because it sums ~n^2 products in float32); (C) a difference in the reference, see below; (D) with identical training outputs and bootstrap signs fed to both, the test statistic agrees to 1e-5 or better, and the bootstrap quantile and p-value agree. Run it with
  `DUAL_REF=/path/to/MMD-HSIC-DUAL python check_dual_vs_reference.py`.
* Level and power: `experiments/dual/`.

## Notes on the reference package

* It uses `np.float_`, which NumPy 2.0 removed, so `train_MMD_DUAL` fails on current NumPy.
* `p_value = sum(T_b > T_obs) / n_per` can be 0 and is slightly anti-conservative when `alpha * n_per` is not an integer.

## Ridge and the number of kernels (found by an independent code audit)

`Sigma` is regularised with an absolute ridge `reg = 1e-8` (the reference's default). With the default 20 kernels
(10 Gaussian, 10 Laplacian bandwidth grids) many bandwidths are nearly collinear: on N(0, I) data with n = 200 per
sample about half of the 20 eigenvalues of `Sigma` sat at the ridge. `L = Sigma^-1/2` then amplifies those directions
by about 1e4 and their signs are essentially arbitrary, which can cost power (it cannot affect the level, which depends
only on the training split). Options: use fewer kernels (`number_bandwidths`), a larger `reg`, or `relative_reg=True`
(ridge = `reg * trace(Sigma) / c`). We have not yet measured how much this matters; see the ablation in `experiments/dual/`.
`fit_*` raises an error if the number of kernels exceeds the number of pairs `C(n, 2)`.

Other behaviour to know: with an odd number of rows HSIC-DUAL drops the last row of each split; a user-supplied
`bandwidths` list is used for both the X and the Y kernel of each type; initial bandwidths fall back to the median of
the *positive* distances when more than half of all distances are zero (binary data); constant data raises `ValueError`.

## Validity

* MMD-DUAL and HSIC-DUAL are exact in finite samples with **both** covariance variants.
  With `covariance="train"`, L and the signs come from the training split only; swapping `x_i` and `y_i` (HSIC: `x_i` and
  `x_{i+n}`) maps `h_ij` to `g_i g_j h_ij`, so the statistic and the bootstrap statistics are exchangeable under H0 and the size
  is at most `floor((B+1) alpha)/(B+1)`. With `covariance="test"` the covariance is recomputed on a random permutation `p` of
  the test data; the guarantee then averages over `p`, because `L(gZ, p) = L(Z, sigma_g p)` with `sigma_g p` again uniform and
  independent of `g`.
* Checked by **complete enumeration** in `experiments/dual_validity/exact_audit.py` (log alongside): over each dataset's whole
  sign-flip orbit and, for `covariance="test"`, all permutations, the exact size equals the bound (0.25 at n = 3, 0.125 at n = 4).
  Conditional on one fixed permutation the size reaches 0.375-0.5, which an earlier check in this project misread as a failure.
* For a fixed `seed` the guarantee holds on average over seeds.
* KSD-DUAL with the wild bootstrap: asymptotic only.

## Empirical findings (study v2, `experiments/dual/results_v2.md`)

R = 120 repetitions per cell, paired exact McNemar tests (uncorrected, ~74 comparisons: treat all but the smallest p-values as
exploratory). DUAL's baselines were also run on the test half only, to separate the cost of splitting from the benefit of learning.

* All DUAL variants of MMD/HSIC kept the level (null rates 0.008-0.092; exact by construction).
* Aggregated tests using *all* the data beat both DUAL and the same tests on the test half (e.g. mean shift 0.375 vs 0.192, p = 0.001).
* Against the test half only, DUAL was indistinguishable on mean shift and BLOB, better under a scale change (0.992 vs 0.917, p = 0.004),
  and HSIC-DUAL was better under linear dependence (0.350 vs 0.158, p = 0.001). DUAL never reached the all-data tests.
* Learned vs fixed bandwidths: no difference for MMD-DUAL; HSIC-DUAL on a sine dependence 0.950 vs 0.867 (p = 0.006, exploratory).
* 6 kernels with `relative_reg=True, reg=1e-3` beat 20 kernels with the reference's ridge under a scale change (0.992 vs 0.883, p = 0.001).
  We recommend `number_bandwidths=3` (6 kernels) and `relative_reg=True`; the defaults stay at the reference's values.
* **KSD-DUAL (experimental) failed its level check with its first defaults** (10 bandwidths, ridge 1e-8): 0.675 rejection under the null at d = 5.
  Its defaults are now 4 bandwidths and a relative ridge (null rates 0.04-0.09, R = 120) and it emits a warning. It showed no power advantage over KSDAgg.
These are small-sample experiments with Gaussian/Laplacian kernels on raw features; they do not test the DUAL paper's deep-kernel results.

## KSD-DUAL with a samplable model (recommended form)

If you can sample from the model, pass `sampler(n, rng) -> (X, score)`:

```python
import numpy as np, kt
def sampler(n, rng):                      # model N(0, I_d): score is -x
    Z = rng.standard_normal((n, 2)); return Z, -Z
X = np.random.default_rng(0).standard_normal((300, 2)) + 0.2
res = kt.goodness_of_fit(X, -X, method="ksddual", sampler=sampler)
```

The covariance is then estimated from a sample of the model (the null covariance DUAL intends) and the threshold from
test-sized datasets simulated from the model. Given the training split, the observed and simulated statistics are i.i.d.
under H0, so the level is exact in finite samples for any bandwidths, kernel count or ridge (Proposition in the paper).
Without a sampler the test falls back to the wild bootstrap with an observed-data covariance, which is only asymptotic and
failed badly in our study; it emits a warning. Results: `experiments/ksddual/results_param.md`.

Results with a sampler (`experiments/ksddual/results_param.md`, R = 120): the configuration that rejected a true null 66.7% of
the time with the wild bootstrap rejects 4.2% of the time with parametric calibration; all parametric variants have null rates
0.033-0.067. Against parametric KSDAgg on the same test half: better under heavy tails (t5: 0.46 vs 0.28, p = 0.001), worse
under a scale change (0.51 vs 0.78), equal under a mean shift. KSDAgg on all rows remains best under scale change and t5.

## Mahalanobis kernel (MMD-DUAL)

`kernels=("gaussian", "mahalanobis")` adds the paper's Mahalanobis kernel `exp(-(x-y)' M (x-y) / bw^2)`. `kt` parameterises
`M = A'A` (positive semi-definite by construction; the authors' code learns M directly) with `A` initialised to the identity, so
before learning it equals the Gaussian kernel (tested). With `learn=True`, A and the bandwidths are learned jointly. Available
for MMD-DUAL only. The learned matrices are in `model.mats`. This is the kernel set the paper uses for BLOB; the reproduction is
`experiments/dual/blob_benchmark.py` (results in `blob.md`).

## BLOB reproduction (`experiments/dual/blob.md`)

With the paper's protocol (Gaussian + Mahalanobis kernels, median bandwidths, 1000 epochs, lr 5e-4, test covariance) kt's
MMD-DUAL has essentially no power on BLOB (0.01-0.11 for N = 50-300; the paper reports 0.13-1.00), with correct level. The
authors' released MMD-DUAL package, run on the same data with its defaults and a Gaussian kernel, also reached only 0.067 at
N = 200 (paper: 0.915); both implementations' learned bandwidths move away from the fine scale. The paper's BLOB runs used the
authors' separate experiment code (not run here). Unresolved.
