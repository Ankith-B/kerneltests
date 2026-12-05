"""KSD-DUAL (EXPERIMENTAL): a DUAL-style goodness-of-fit test with learned Stein-kernel bandwidths.

This is *not* part of the DUAL paper (Zhou et al., NeurIPS 2025), whose authors list goodness-of-fit
testing as future work. It transfers their recipe to the kernel Stein discrepancy (KSD):

* per-bandwidth KSD U-statistics U (IMQ Stein kernel, beta = 1/2, as in KSDAgg);
* ``Sigma`` = second-order covariance estimate sum_{i<j} h_a h_b (paper Eq. 3) computed on the *observed
  training sample* (for MMD, DUAL simulates the null by permutation; for KSD there is no label to permute, and
  sampling from the model is not generally possible);
* ``L = Sigma^{-1/2}``, signs ``F_train = sgn(L U_train)``, training by maximising ``n^2 U' Sigma^-1 U`` over
  log-bandwidths (JAX), selection inference and a Rademacher wild bootstrap on the test split.

Parametric calibration (``sampler=``): when the model can be sampled, pass ``sampler(n, rng) -> (X, score)``. Then
(i) ``Sigma`` is estimated from a sample drawn from the null (the model), as DUAL intends, instead of from the observed data,
and (ii) the threshold is calibrated by simulating test-sized datasets from the model instead of by the wild bootstrap.
Given the training split (which fixes L and the signs), the observed statistic and the simulated ones are i.i.d. under H0,
so the test has exact finite-sample level ``floor((B+1) alpha)/(B+1)``. This is the configuration we recommend.

What is and is not established without a sampler:

* Because ``L`` and ``F_train`` depend only on the training split and the wild bootstrap is applied to the test split
  alone, the test has the same structure as DUAL with ``covariance="train"``. The wild bootstrap is only
  *asymptotically* valid for the KSD (Chwialkowski et al., 2016); there is no finite-sample level guarantee here.
* Using the observed sample for ``Sigma`` means that under an alternative ``Sigma`` also contains the (non-null) mean of the
  statistics. This is a heuristic whitening, not DUAL's null covariance. Its power benefit is an empirical
  question: see ``experiments/ksddual``.
"""
from __future__ import annotations

import math
import warnings
from typing import Any, Dict

import numpy as np
from scipy.spatial.distance import pdist

from .dual import DualModel, _check_seed, _inv_sqrt, _pos_int, _sgn, _sigma, _U, _as_float_2d

BETA = 0.5


def _stein_parts(X, S):
    """Bandwidth-independent terms of the IMQ Stein kernel (see kt.ksdagg)."""
    norms = np.sum(X ** 2, -1)
    dists = np.maximum(-2 * X @ X.T + norms[:, None] + norms[None, :], 0.0)
    diffs = np.sum(X * S, -1)[:, None] - X @ S.T
    diffs = diffs + diffs.T
    return dists, diffs, S @ S.T


def _stein_stack(xp, parts, bws, p):
    """(c, n, n) stack of IMQ Stein kernel matrices with zero diagonals."""
    dists, diffs, SS = parts
    n = dists.shape[0]
    off = 1.0 - xp.eye(n)
    out = []
    for bw in bws:
        g = 1.0 / bw ** 2
        res = 1.0 + g * dists
        r1 = res ** (-BETA - 1)
        H = (SS * res ** (-BETA) + 2 * BETA * g * r1 * diffs
             + 2 * (BETA * g * r1 * p - 2 * BETA * (BETA + 1) * g ** 2 * dists * res ** (-BETA - 2)))
        out.append(H * off)
    return xp.stack(out)


def _default_bandwidths(X, number):
    d = pdist(X[:500], "euclidean"); d = d[d > 0]
    lam_max = max(np.max(d), 2.0) if d.size else 2.0
    power = lam_max ** (1.0 / (number - 1))
    return np.array([power ** i / X.shape[1] for i in range(number)])


def _sample(sampler, n, rs, d):
    out = sampler(n, rs)
    if not (isinstance(out, tuple) and len(out) == 2):
        raise ValueError("sampler(n, rng) must return a pair (X, score)")
    X0 = np.asarray(out[0], dtype=float); S0 = np.asarray(out[1], dtype=float)
    if X0.shape != (n, d) or S0.shape != (n, d) or not (np.all(np.isfinite(X0)) and np.all(np.isfinite(S0))):
        raise ValueError(f"sampler must return finite arrays X and score of shape ({n}, {d})")
    return X0, S0


def _learn(Xtr, Str, logbw0, epochs, batch_size, lr, reg, rs, relative=False, sampler=None):
    from .backends import require_jax
    jax = require_jax()
    import jax.numpy as jnp
    n = Xtr.shape[0]
    b = min(batch_size, n)
    if b < 4:
        raise ValueError("training mini-batch too small")
    p_dim = Xtr.shape[1]

    def loss(logbw, dists, diffs, SS, d0, f0, s0):
        H = _stein_stack(jnp, (dists, diffs, SS), jnp.exp(logbw), p_dim)
        U = _U(jnp, H)
        H0 = _stein_stack(jnp, (d0, f0, s0), jnp.exp(logbw), p_dim)       # null sample (or the batch itself)
        return -(b ** 2) * U @ jnp.linalg.solve(_sigma(jnp, H0, reg, relative), U)

    vg = jax.jit(jax.value_and_grad(loss))
    p = jnp.asarray(logbw0); m = jnp.zeros_like(p); v = jnp.zeros_like(p)
    step = 0
    for _ in range(epochs):
        idx = rs.permutation(n)
        for j in range(n // b):
            rows = idx[j * b:(j + 1) * b]
            parts = _stein_parts(Xtr[rows], Str[rows])
            parts0 = _stein_parts(*_sample(sampler, b, rs, p_dim)) if sampler is not None else parts
            _, g = vg(p, *parts, *parts0)
            step += 1
            m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
            p = p - lr * (m / (1 - 0.9 ** step)) / (jnp.sqrt(v / (1 - 0.999 ** step)) + 1e-8)
    return np.asarray(p)


def fit_ksddual(X_train, score_train, number_bandwidths=4, bandwidths=None, learn=True, epochs=300,
                batch_size=100, learning_rate=1e-3, reg=1e-3, seed=42, relative_reg=True, sampler=None) -> DualModel:
    """Training phase of KSD-DUAL. ``score_train`` is grad log p of the model at ``X_train``.

    EXPERIMENTAL. The defaults (4 bandwidths, relative ridge 1e-3) differ from the DUAL-style defaults (10 bandwidths,
    absolute ridge 1e-8) because the latter gave a rejection rate of 0.675 under the null in d = 5 (n = 300) in our study:
    with many nearly collinear bandwidths the whitening amplifies directions in which the asymptotic wild bootstrap is poor.
    Even the new defaults were somewhat above the nominal level in that study (0.075-0.09, R = 120), and no power advantage
    over KSDAgg was found. Do not use for decisions without checking the level on your problem.
    """
    if sampler is None:
        warnings.warn("KSD-DUAL without a sampler is experimental: its level is only asymptotic and was above nominal in "
                      "simulations. Pass sampler(n, rng) -> (X, score) for an exact parametric test (see docs/dual.md).",
                      UserWarning, stacklevel=2)
    elif not callable(sampler):
        raise ValueError("sampler must be a callable sampler(n, rng) -> (X, score)")
    X = _as_float_2d("X_train", X_train); S = _as_float_2d("score_train", score_train)
    if X.shape != S.shape:
        raise ValueError("X_train and score_train must have the same shape")
    if X.shape[0] < 4:
        raise ValueError("need at least 4 training samples")
    if not (np.isscalar(reg) and reg > 0):
        raise ValueError("reg must be a positive number")
    _pos_int("epochs", epochs, 0); _pos_int("batch_size", batch_size, 4)
    if not learning_rate > 0:
        raise ValueError("learning_rate must be positive")
    if bandwidths is None:
        number_bandwidths = _pos_int("number_bandwidths", number_bandwidths, 2)
        bws0 = _default_bandwidths(X, number_bandwidths)
    else:
        bws0 = np.asarray(bandwidths, dtype=float).ravel()
        if bws0.size == 0 or not np.all(np.isfinite(bws0)) or not np.all(bws0 > 0):
            raise ValueError("bandwidths must be a non-empty 1-D array of positive finite values")
    rs = np.random.RandomState(_check_seed(seed))
    info: Dict[str, Any] = {"learned": False, "experimental": sampler is None,
                            "calibration": "parametric" if sampler is not None else "wild bootstrap", "sampler": sampler}
    bws = bws0
    if learn:
        bws = np.exp(_learn(X, S, np.log(bws0), epochs, batch_size, learning_rate, reg, rs, relative_reg, sampler))
        info.update(learned=True, bandwidths_initial=bws0)
    parts = _stein_parts(X, S)
    H = _stein_stack(np, parts, bws, X.shape[1])
    n = X.shape[0]
    U = _U(np, H)
    if sampler is not None:      # null covariance from a sample of the model, as DUAL intends
        H0 = _stein_stack(np, _stein_parts(*_sample(sampler, n, rs, X.shape[1])), bws, X.shape[1])
    else:
        H0 = H
    L = _inv_sqrt(_sigma(np, H0, reg, relative_reg))
    info["T_train"] = float(n ** 2 * np.sum((L @ U) ** 2))
    return DualModel(problem="ksd", names=tuple("imq" for _ in bws), bandwidths=bws, L=L, F=_sgn(L @ U),
                     U=U, reg=reg, relative_reg=relative_reg, dims=(X.shape[1],), info=info)


def test_ksddual(model: DualModel, X_test, score_test, alpha=0.05, n_bootstrap=1000, seed=42,
                 return_details=False, sampler=None):
    """Testing phase of KSD-DUAL: selection inference, calibrated by simulation from the model if a sampler is available
    (given here or at fit time; exact level), otherwise by the Rademacher wild bootstrap (asymptotic)."""
    if model.problem != "ksd":
        raise ValueError("model was not trained with fit_ksddual")
    X = _as_float_2d("X_test", X_test); S = _as_float_2d("score_test", score_test)
    if X.shape != S.shape:
        raise ValueError("X_test and score_test must have the same shape")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    Bn = _pos_int("n_bootstrap", n_bootstrap)
    seed = _check_seed(seed)
    if model.dims and X.shape[1] != model.dims[0]:
        raise ValueError(f"test data has {X.shape[1]} features but the model was trained on {model.dims[0]}")
    n = X.shape[0]
    if n < 2:
        raise ValueError("too few test samples")
    H = _stein_stack(np, _stein_parts(X, S), model.bandwidths, X.shape[1])
    c = len(model.bandwidths)
    U = _U(np, H)
    sampler = sampler if sampler is not None else model.info.get("sampler")
    rs = np.random.RandomState(seed)
    if sampler is not None:      # parametric bootstrap: simulate test-sized datasets from the model
        Ub = np.empty((c, Bn))
        for b in range(Bn):
            Xb, Sb = _sample(sampler, n, rs, X.shape[1])
            Ub[:, b] = _U(np, _stein_stack(np, _stein_parts(Xb, Sb), model.bandwidths, X.shape[1]))
    else:
        eps = rs.choice([-1.0, 1.0], size=(n, Bn))
        Ub = np.stack([np.sum(eps * (H[k] @ eps), axis=0) for k in range(c)]) / (n * (n - 1))
    half, half_b = model.L @ U, model.L @ Ub
    F = _sgn(half) == model.F
    Fb = _sgn(half_b) == model.F[:, None]
    T = n ** 2 * float(np.sum((F * half) ** 2))
    Tb = n ** 2 * np.sum((Fb * half_b) ** 2, axis=0)
    allT = np.append(Tb, T)
    thr = float(np.sort(allT)[int(np.ceil((Bn + 1) * (1 - alpha))) - 1])
    reject = int(T > thr)
    if not return_details:
        return reject
    return reject, {"statistic": T, "threshold": thr, "p_value": float((1 + np.sum(Tb >= T)) / (Bn + 1)),
                    "selected": F, "U": U, "bandwidth": model.bandwidths, "kernel": ["imq"] * c,
                    "bootstrap_statistics": Tb, "T_unselected": n ** 2 * float(np.sum(half ** 2)),
                    "train_info": {k: v for k, v in model.info.items() if k != "sampler"},
                    "calibration": "parametric" if sampler is not None else "wild bootstrap"}


def ksddual(X, score_X, alpha=0.05, train_fraction=0.5, n_bootstrap=1000, seed=42, return_details=False,
            **fit_kwargs):
    """KSD-DUAL goodness-of-fit test (experimental). Splits rows, learns bandwidths, tests."""
    X = _as_float_2d("X", X); S = _as_float_2d("score_X", score_X)
    if X.shape != S.shape:
        raise ValueError("X and score_X must have the same shape")
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    seed = _check_seed(seed)
    perm = np.random.RandomState(seed).permutation(X.shape[0])
    k = int(round(X.shape[0] * train_fraction))
    tr, te = perm[:k], perm[k:]
    model = fit_ksddual(X[tr], S[tr], seed=seed, **fit_kwargs)
    return test_ksddual(model, X[te], S[te], alpha=alpha, n_bootstrap=n_bootstrap, seed=seed + 1,
                        return_details=return_details)
