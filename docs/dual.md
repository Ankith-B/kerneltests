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
| `Sigma` scale | `n^2 / C(n,2)^2` | `N^2 / C(N,2)^2` with `N = 2n` | paper's; changes `T` by a constant, no decision |
| p-value / threshold | finite-sample quantile incl. observed (Eq. 10) | `#{T_b > T} / B` | paper's Eq. 10 |
| `sgn(0)` | `+1` | `0` (`torch.sign`) | `+1` |
| Bandwidth parameterisation | raw | raw | log-space, stays positive |
| Kernels | Gaussian, Laplacian, Mahalanobis, deep | same (package: Gaussian, Laplacian) | Gaussian, Laplacian |
| Unequal sample sizes | - | not supported by the bootstrap | not supported (`ValueError`) |

`HSIC-DUAL` follows the paper's definitions only: its public package code was not available when this
module was written. In `kt`, the kernel pool for HSIC pairs the i-th bandwidth of the `X` grid with the i-th
bandwidth of the `Y` grid for each kernel type.

## Verification status

* Unit tests (`tests/test_dual.py`) check the vectorised U-statistic, `Sigma` and HSIC h-function against
  literal double-loop implementations of the paper's formulas, plus scale equivariance, the `c = 1`
  signal-to-noise identity, level, power and input validation.
* `check_dual_vs_reference.py` compares every intermediate quantity with the authors' package by feeding it
  the same random draws. **Status: written, not yet run to completion** (see the paper's TODO list). Run it with
  `DUAL_REF=/path/to/MMD-HSIC-DUAL python check_dual_vs_reference.py`.
* Level and power: `experiments/dual/`.

## Notes on the reference package (for its authors)

* It uses `np.float_`, which NumPy 2.0 removed, so `train_MMD_DUAL` fails on current NumPy.
* `p_value = sum(T_b > T_obs) / n_per` can be 0 and is slightly anti-conservative when `alpha * n_per` is not an integer.
