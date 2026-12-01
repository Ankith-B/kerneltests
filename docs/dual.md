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

## Validity (what is exact and what is not)

* `covariance="train"` (default), MMD-DUAL and HSIC-DUAL: exact in finite samples, conditionally on the training split.
  Swapping `x_i` and `y_i` (HSIC: `x_i` and `x_{i+n}`) maps `h_ij` to `g_i g_j h_ij`, so the statistic and the bootstrap
  statistics are exchangeable under H0; size is at most `floor((B+1) alpha) / (B+1)`. For a fixed `seed` this holds on
  average over seeds. Checked by a unit test and by `experiments/dual_validity/f1_identity.py`.
* `covariance="test"`: exact for HSIC-DUAL, **not exact for MMD-DUAL** (a warning is raised): the recomputed covariance is
  not invariant to the sign flips (exhaustive check at n = 6: conditional rejection rate up to 0.121 > 0.094 bound; no
  marginal excess found in Monte Carlo).
* KSD-DUAL: asymptotic only (the KSD wild bootstrap is asymptotically valid under a Lipschitz condition).
