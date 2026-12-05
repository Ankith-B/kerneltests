# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.0] - 2026-12-05

### Added
- MMD-DUAL Mahalanobis kernel (`kernels=("gaussian", "mahalanobis")`, M = A'A learned jointly with the bandwidths).
- KSD-DUAL `sampler=` option: null covariance and exact parametric calibration.
- Exhaustive finite-sample size audit of the DUAL tests (`experiments/dual_validity/exact_audit.py`).
- MMDAgg, KSDAgg and MMD-FUSE accept NumPy integers for integer arguments.
- `experiments/parity/`: parity checks re-run against pinned reference commits (`run_all.sh`), logs, a generated `SUMMARY.md`, and a script that demonstrates the five reference defects (`check_reference_defects.py`). The parity scripts read the reference location from `REF_*` environment variables.
- Regression tests for reference defects (ii) and (v).
- `kt.dual`: MMD-DUAL and HSIC-DUAL (Zhou, Tian, Peng, Lei, Schrab, Sutherland, Liu; NeurIPS 2025), reachable as `kt.two_sample(..., method="mmddual")` and `kt.independence(..., method="hsicdual")`. Gaussian and Laplacian kernels, bandwidth learning with optional JAX, selection inference, wild bootstrap. Parity script against the authors' reference: `check_dual_vs_reference.py` (see `docs/dual.md` for its status).
- Optional JAX backend for MMDAgg: `mmdagg(..., backend="jax")` (install with `pip install kerneltests[jax]`). Jit-compiled, vmap-batched kernel matrices and resampled statistics in float64; same NumPy random draws, identical decisions to `backend="numpy"` on the 152-case sweep (`check_jax_backend.py`). GPU-capable but untested on GPU.
- `kt.two_sample` (MMDAgg) and `kt.goodness_of_fit` (KSDAgg) entry points, which return `kt.TestResult`.
- `kt.mmdagg.mmdagg`, supporting every reference kernel option, all four weightings, and wild-bootstrap and permutation calibration.
- `kt.ksdagg.ksdagg`, supporting the IMQ Stein kernel with wild-bootstrap and parametric calibration and user-supplied bandwidths.
- `kt.independence` (HSICAggInc) and the `"mmdagginc"` / `"ksdagginc"` methods, via `kt.agginc.agginc` and `kt.agginc.inc` (incomplete U-statistics; all reference options).
- MMDAgg `fast=True` (default): equal-sample-size wild bootstrap evaluated with an n x n matrix, 2.2-2.8x faster than the reference (measured, `experiments/parity/bench_fast.log`); `fast=False` reproduces the reference bit-for-bit.
- `kt.mmdfuse.mmdfuse` and `kt.two_sample(..., method="mmdfuse")`: MMD-FUSE (Biggs, Schrab, Gretton, NeurIPS 2023), NumPy port of the JAX reference with all 14 kernels; parity checked with shared permutations (`check_mmdfuse_vs_reference.py`).
- Documentation, CI (Linux, macOS and Windows; Python 3.9 to 3.13) and coverage gates.

### Fixed (relative to the reference implementations)
- MMDAgg: Gaussian-kernel p-values duplicated the Laplace ones for `kernel="laplace_gaussian"` (`p_vals[i]` was used instead of `p_vals[idx]`).
- AggInc: `warnings` was used but never imported, raising `NameError` for non-default `number_bandwidths` (hsic) or `hsic_collection_parameters` (mmd/ksd).
- AggInc: the HSIC bandwidth check validated `bandwidths[0]` twice, letting an empty second list through.
- AggInc: `batch_size="auto"` produced a single batch sized to all RAM (about 9 GB at n=2000, out-of-memory); batches are now capped at about 256 MB.
- KSDAgg: removed a spurious internal `AssertionError` caused by floating-point disagreement between two equivalent rejection rules.
