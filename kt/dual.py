"""MMD-DUAL and HSIC-DUAL (Zhou, Tian, Peng, Lei, Schrab, Sutherland, Liu; NeurIPS 2025).

DUAL aggregates several kernels through a studentised multivariate U-statistic: for a kernel set
K = {k_1, ..., k_c} let U be the vector of per-kernel U-statistics and Sigma the second-order
covariance matrix of the U-statistics under H0 (paper Eq. 3). With L = Sigma^{-1/2},

    T = n^2 || L U ||^2                                               (paper Eq. 4)

Kernels (here: bandwidths) are learned on a training split by maximising T (Eq. 5), and the test
split is used with *selection inference*: only components whose sign of L U agrees between the
training and the test split enter the statistic (Eqs. 6-9), calibrated by a wild bootstrap (Eq. 10-11).

This module is an independent re-implementation from the paper. Where the paper leaves details open
we follow the MIT-licensed reference package https://github.com/yeager20001118/MMD-HSIC-DUAL
(Copyright (c) 2025 Xunye Tian), which implements MMD-DUAL. Its HSIC-DUAL code was not public when
this module was written, so HSIC-DUAL here follows the paper's definitions only. No code was copied from
the authors' separate, unlicensed reproducibility repository.

Differences from the reference package (all deliberate; see ``docs/dual.md``):

* Calibration uses the finite-sample form of paper Eq. 10 (the observed statistic is one of the B + 1
  values), the reference uses ``p = #{T_b > T} / B``.
* ``sgn(0) = +1`` as in the paper (``torch.sign(0) = 0`` in the reference).
* Bandwidths are trained in log-space so they stay positive.
* ``covariance="train"`` (default) re-uses the training-phase Sigma, as the released package does;
  ``covariance="test"`` recomputes it on a random permutation of the test split, as written in the paper (footnote 9).
  Both are exact in finite samples. For "test" the guarantee averages over the test's own random permutation: if the data
  are g Z, then L(g Z, p) = L(Z, sigma_g p) and sigma_g p is again a uniform permutation independent of g, so the usual
  sign-flip exchangeability argument applies with a fixed L. ``experiments/dual_validity/exact_audit.py`` verifies this by
  complete enumeration (exact size equals the bound); conditional on a *fixed* permutation the size can exceed the bound,
  which is why the permutation must be drawn independently of the data (it is: ``rs_null``).
* Only Gaussian and Laplacian kernels on the raw features are supported (no deep or Mahalanobis kernels).
* Equal sample sizes are required (wild bootstrap).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Tuple

import numpy as np
from scipy.spatial.distance import cdist

KERNELS = ("gaussian", "laplacian", "mahalanobis")   # mahalanobis: MMD-DUAL only
INITS = ("agg", "fuse")
_DEFAULT_INIT = {"gaussian": "agg", "laplacian": "fuse", "mahalanobis": "agg"}   # as in the reference package


# ----------------------------------------------------------------------------------------------
# kernels and h-matrices (written for numpy and jax.numpy alike)
# ----------------------------------------------------------------------------------------------
def _k(xp, D, name, bw):
    if name == "gaussian":
        return xp.exp(-(D ** 2) / bw ** 2)
    if name == "laplacian":
        return xp.exp(-D / bw)
    raise ValueError(f"unknown kernel {name!r}; available: {KERNELS}")


def _mahalanobis_k(xp, Z, A, bw):
    """exp(-(z_i - z_j)' M (z_i - z_j) / bw^2) with M = A'A (positive semi-definite by construction)."""
    ZA = Z @ A.T
    sq = xp.sum(ZA ** 2, axis=1)
    Dm = xp.maximum(sq[:, None] + sq[None, :] - 2.0 * (ZA @ ZA.T), 0.0)
    return xp.exp(-Dm / bw ** 2)


def _stack_mmd(xp, D, names, bws, n, Z=None, mats=None):
    """(c, n, n) stack of h-matrices of the unbiased MMD^2, zero diagonal. ``D``: distances of [X; Y].

    ``Z`` (the pooled data) and ``mats`` (one matrix A per Mahalanobis kernel, None otherwise) are needed only for
    Mahalanobis kernels.
    """
    off = 1.0 - xp.eye(n)
    out = []
    for k, (name, bw) in enumerate(zip(names, bws)):
        K = _mahalanobis_k(xp, Z, mats[k], bw) if name == "mahalanobis" else _k(xp, D, name, bw)
        kxx, kyy, kxy = K[:n, :n] * off, K[n:, n:] * off, K[:n, n:] * off
        out.append(kxx + kyy - kxy - kxy.T)
    return xp.stack(out)


def _stack_hsic(xp, DX, DY, names, bws, n):
    """(c, n, n) stack of HSIC h-matrices on the n quadruples (x_i, x_{i+n}, y_i, y_{i+n}).

    ``names``: per kernel a pair (name_x, name_y); ``bws``: array (c, 2).
    """
    off = 1.0 - xp.eye(n)
    out = []
    for (nx, ny), (bx, by) in zip(names, bws):
        Kx, Ky = _k(xp, DX, nx, bx), _k(xp, DY, ny, by)
        hx = Kx[:n, :n] + Kx[n:, n:] - Kx[:n, n:] - Kx[n:, :n]
        hy = Ky[:n, :n] + Ky[n:, n:] - Ky[:n, n:] - Ky[n:, :n]
        out.append(hx * hy / 4.0 * off)
    return xp.stack(out)


def _U(xp, H):
    n = H.shape[1]
    return xp.sum(H, axis=(1, 2)) / (n * (n - 1))


def _sigma(xp, H0, reg, relative=False):
    """Paper Eq. 3: n^2 C(n,2)^-2 sum_{i<j} h_a h_b, plus a ridge.

    The ridge is ``reg * I`` (the reference's absolute 1e-8) or, with ``relative=True``,
    ``reg * trace(Sigma)/c * I`` so that it scales with the kernels' variance.
    """
    c, n, _ = H0.shape
    M = H0.reshape(c, -1)
    S = (n ** 2 / math.comb(n, 2) ** 2) * 0.5 * (M @ M.T)  # sum over i<j (h symmetric, zero diagonal)
    ridge = reg * (xp.trace(S) / c) if relative else reg
    return S + ridge * xp.eye(c)


def _inv_sqrt(S):
    w, V = np.linalg.eigh(S)
    if w.min() <= 0 or not np.all(np.isfinite(w)):
        raise ValueError("the estimated covariance of the kernel statistics is not positive definite; "
                         "increase `reg` or use fewer/less similar kernels")
    return (V / np.sqrt(w)) @ V.T


def _sgn(a):
    return np.where(a >= 0, 1.0, -1.0)


# ----------------------------------------------------------------------------------------------
# bandwidth initialisation
# ----------------------------------------------------------------------------------------------
def _init_bandwidths(D, number, how):
    pos = D[D > 0]
    if pos.size == 0:
        raise ValueError("all pairwise distances are zero (constant data); cannot choose bandwidths")
    med = float(np.median(D))
    if med <= 0:      # more than half of all pairwise distances are 0 (e.g. binary data): use the positive ones
        med = float(np.median(pos))
    if how == "agg":
        return np.array([2.0 ** (-(number - 1) / 2 + i) * med for i in range(number)])
    if how == "fuse":
        D2 = D + (D == 0) * med
        dd = np.sort(D2.ravel())
        lo = dd[int(np.floor(len(dd) * 0.05))] / 2
        hi = dd[int(np.floor(len(dd) * 0.95))] * 2
        return np.linspace(lo, hi, number)
    raise ValueError(f"init must be one of {INITS}")


# ----------------------------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DualModel:
    """Output of the training phase: kernels, the whitening matrix L and the training signs F."""
    problem: str                      # "mmd", "hsic" or "ksd"
    names: Tuple[Any, ...]            # per kernel: name (mmd) or (name_x, name_y) (hsic)
    bandwidths: np.ndarray            # (c,) for mmd, (c, 2) for hsic
    L: np.ndarray                     # (c, c) = Sigma_train^{-1/2}
    F: np.ndarray                     # (c,) in {-1, +1}: sgn(L U_train)
    U: np.ndarray                     # (c,) training U-statistics
    reg: float
    relative_reg: bool = False
    dims: Tuple[int, ...] = ()        # feature dimensions seen in training (checked at test time)
    mats: Tuple[Any, ...] = ()        # per kernel: matrix A of a Mahalanobis kernel (M = A'A), else None
    info: Dict[str, Any] = field(default_factory=dict, repr=False)


def _as_float_2d(name, A):
    A = np.asarray(A, dtype=float)
    if A.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array")
    if A.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one feature")
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{name} must contain only finite values")
    return A


def _pos_int(name, v, minimum=1):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}")
    return int(v)


def _check_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative int")
    return int(seed)


def _check_common(kernels, number_bandwidths, init, reg, alpha=None):
    kernels = (kernels,) if isinstance(kernels, str) else tuple(kernels)
    if not kernels or any(k not in KERNELS for k in kernels):
        raise ValueError(f"kernels must be a non-empty collection from {KERNELS}")
    if isinstance(number_bandwidths, (int, np.integer)) and not isinstance(number_bandwidths, bool):
        number_bandwidths = (int(number_bandwidths),) * len(kernels)
    elif isinstance(number_bandwidths, bool):
        raise ValueError("number_bandwidths must be an int >= 1 (or one int per kernel)")
    number_bandwidths = tuple(_pos_int("number_bandwidths", v) for v in number_bandwidths)
    if len(number_bandwidths) != len(kernels):
        raise ValueError("number_bandwidths needs one entry per kernel")
    if init is None:
        init = tuple(_DEFAULT_INIT[k] for k in kernels)
    init = (init,) * len(kernels) if isinstance(init, str) else tuple(init)
    if len(init) != len(kernels) or any(i not in INITS for i in init):
        raise ValueError(f"init must be one of {INITS}, one per kernel")
    if not (np.isscalar(reg) and np.isfinite(reg) and reg > 0):
        raise ValueError("reg must be a positive finite number")
    if alpha is not None and not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    return kernels, number_bandwidths, init


# ----------------------------------------------------------------------------------------------
# training (optional JAX)
# ----------------------------------------------------------------------------------------------
def _learn_logbw(problem, names, logbw0, D, n_units, epochs, batch_size, lr, reg, rs, relative=False, mats0=None):
    """Adam on the log-bandwidths, maximising T on random mini-batches (paper Eq. 5).

    ``n_units``: samples per group (mmd) or paired rows (hsic).
    """
    from .backends import require_jax
    jax = require_jax()
    import jax.numpy as jnp

    b = min(batch_size, n_units)
    if problem == "hsic":
        b -= b % 2
    n_pairs = b if problem == "mmd" else b // 2
    if n_pairs < 2:
        raise ValueError("training mini-batch too small; increase batch_size or the training sample size")

    mpos = [i for i, nm in enumerate(names) if nm == "mahalanobis"]

    def unpack(params):
        mats = [None] * len(names)
        for j, i in enumerate(mpos):
            mats[i] = params["A"][j]
        return jnp.exp(params["logbw"]), mats

    def stat(params, Ds, Dn):
        bw, mats = unpack(params)
        if problem == "mmd":
            H = _stack_mmd(jnp, Ds[0], names, bw, n_pairs, Z=Ds[1], mats=mats)
            H0 = _stack_mmd(jnp, Dn[0], names, bw, n_pairs, Z=Dn[1], mats=mats)
        else:
            H = _stack_hsic(jnp, Ds[0], Ds[1], names, bw, n_pairs)
            H0 = _stack_hsic(jnp, Dn[0], Dn[1], names, bw, n_pairs)
        U = _U(jnp, H)
        S = _sigma(jnp, H0, reg, relative)
        return n_pairs ** 2 * U @ jnp.linalg.solve(S, U)

    vg = jax.jit(jax.value_and_grad(lambda p, Ds, Dn: -stat(p, Ds, Dn)))

    tm = jax.tree_util.tree_map
    p = {"logbw": jnp.asarray(logbw0),
         "A": jnp.asarray(np.stack([mats0[i] for i in mpos])) if mpos else jnp.zeros((0, 1, 1))}
    m = tm(jnp.zeros_like, p); v = tm(jnp.zeros_like, p)
    b1, b2, eps = 0.9, 0.999, 1e-8
    step = 0
    n_batches = n_units // b
    for _ in range(epochs):
        if problem == "mmd":
            ix, iy = rs.permutation(n_units), rs.permutation(n_units)
        else:
            ix = rs.permutation(n_units)
        for j in range(n_batches):
            if problem == "mmd":
                bx = ix[j * b:(j + 1) * b]
                by = iy[j * b:(j + 1) * b]
                rows = np.concatenate([bx, n_units + by])
                Db = D[0][np.ix_(rows, rows)]; Zb = D[1][rows]
                pm = rs.permutation(2 * b)
                Ds, Dn = (Db, Zb), (Db[np.ix_(pm, pm)], Zb[pm])
            else:
                rows = ix[j * b:(j + 1) * b]
                DXb = D[0][np.ix_(rows, rows)]; DYb = D[1][np.ix_(rows, rows)]
                pm = rs.permutation(b)
                Ds, Dn = (DXb, DYb), (DXb, DYb[np.ix_(pm, pm)])
            _, g = vg(p, Ds, Dn)
            step += 1
            m = tm(lambda a, c: b1 * a + (1 - b1) * c, m, g)
            v = tm(lambda a, c: b2 * a + (1 - b2) * c * c, v, g)
            p = tm(lambda q, a, c: q - lr * (a / (1 - b1 ** step)) / (jnp.sqrt(c / (1 - b2 ** step)) + eps), p, m, v)
    mats = [None] * len(names)
    for j, i in enumerate(mpos):
        mats[i] = np.asarray(p["A"][j])
    return np.asarray(p["logbw"]), mats


# ----------------------------------------------------------------------------------------------
# fit
# ----------------------------------------------------------------------------------------------
def _train_stack(problem, names, bws, D, n, mats=None):
    if problem == "mmd":
        return _stack_mmd(np, D[0], names, bws, n, Z=D[1], mats=mats)
    return _stack_hsic(np, D[0], D[1], names, bws, n)


def _null_D(problem, D, n, rs):
    """Distance matrices of one null resample (labels permuted for mmd, Y rows permuted for hsic)."""
    p = rs.permutation(2 * n)
    if problem == "mmd":
        return (D[0][np.ix_(p, p)], D[1][p])
    return (D[0], D[1][np.ix_(p, p)])


def _initial_kernels(problem, kernels, number_bandwidths, init, bandwidths, D):
    if bandwidths is not None:
        bandwidths = [np.asarray(b, dtype=float).ravel() for b in bandwidths]
        if len(bandwidths) != len(kernels) or any(
                b.size == 0 or not np.all(np.isfinite(b)) or not np.all(b > 0) for b in bandwidths):
            raise ValueError("bandwidths must be one non-empty array of positive finite values per kernel")
    names, rows = [], []
    for ki, kern in enumerate(kernels):
        if problem == "mmd":
            grid = bandwidths[ki] if bandwidths is not None else _init_bandwidths(D[0], number_bandwidths[ki], init[ki])
            for b in grid:
                names.append(kern); rows.append(float(b))
        else:
            if bandwidths is not None:
                gx = gy = bandwidths[ki]
            else:
                gx = _init_bandwidths(D[0], number_bandwidths[ki], init[ki])
                gy = _init_bandwidths(D[1], number_bandwidths[ki], init[ki])
            for bx, by in zip(gx, gy):
                names.append((kern, kern)); rows.append((float(bx), float(by)))
    return tuple(names), np.asarray(rows, dtype=float)


def _fit_problem(problem, A, B_, kernels, number_bandwidths, init, bandwidths, learn, epochs, batch_size,
                 learning_rate, reg, seed, relative_reg=False):
    seed = _check_seed(seed)
    ss = np.random.SeedSequence(seed)
    rs_train, rs_null = (np.random.RandomState(int(s.generate_state(1)[0])) for s in ss.spawn(2))
    if problem == "mmd":
        n = A.shape[0]
        Z = np.vstack([A, B_])
        D = (cdist(Z, Z), Z)
        n_units = n
    else:
        if "mahalanobis" in kernels:
            raise ValueError("the mahalanobis kernel is available for MMD-DUAL only")
        n = A.shape[0] // 2
        A, B_ = A[:2 * n], B_[:2 * n]
        D = (cdist(A, A), cdist(B_, B_))
        n_units = 2 * n
    names, bws0 = _initial_kernels(problem, kernels, number_bandwidths, init, bandwidths, D)
    if len(names) > math.comb(n, 2):
        raise ValueError(f"{len(names)} kernels but only {math.comb(n, 2)} pairs: the covariance of the "
                         "kernel statistics would be singular; use fewer kernels or more training data")
    info: Dict[str, Any] = {"learned": False}
    bws = bws0
    mats = [np.eye(A.shape[1]) if nm == "mahalanobis" else None for nm in names] if problem == "mmd" else [None] * len(names)
    if learn:
        logbw, mats = _learn_logbw(problem, names, np.log(bws0), D, n_units, epochs, batch_size,
                                   learning_rate, reg, rs_train, relative_reg, mats0=mats)
        bws = np.exp(logbw)
        info.update(learned=True, bandwidths_initial=bws0)
    mats = tuple(mats)
    H = _train_stack(problem, names, bws, D, n, mats)
    H0 = _train_stack(problem, names, bws, _null_D(problem, D, n, rs_null), n, mats)
    U = _U(np, H)
    L = _inv_sqrt(_sigma(np, H0, reg, relative_reg))
    F = _sgn(L @ U)
    info["T_train"] = float(n ** 2 * np.sum((L @ U) ** 2))
    dims = (A.shape[1],) if problem == "mmd" else (A.shape[1], B_.shape[1])
    return DualModel(problem=problem, names=names, bandwidths=bws, L=L, F=F, U=U, reg=reg,
                     relative_reg=relative_reg, dims=dims, mats=mats, info=info)


# ----------------------------------------------------------------------------------------------
# public API
# ----------------------------------------------------------------------------------------------
def fit_mmddual(X_train, Y_train, kernels=("gaussian", "laplacian"), number_bandwidths=10,
                init=None, bandwidths=None, learn=True, epochs=1000, batch_size=100,
                learning_rate=5e-4, reg=1e-8, seed=42, relative_reg=False) -> DualModel:
    """Training phase of MMD-DUAL on equally sized training samples (``learn=True`` needs JAX)."""
    X = _as_float_2d("X_train", X_train); Y = _as_float_2d("Y_train", Y_train)
    if X.shape != Y.shape:
        raise ValueError("MMD-DUAL needs X_train and Y_train of the same shape")
    if X.shape[0] < 4:
        raise ValueError("need at least 4 training samples per sample")
    kernels, nb, init = _check_common(kernels, number_bandwidths, init, reg)
    for nme, v in (("epochs", epochs), ("batch_size", batch_size)):
        _pos_int(nme, v, 0 if nme == "epochs" else 4)
    if not learning_rate > 0:
        raise ValueError("learning_rate must be positive")
    return _fit_problem("mmd", X, Y, kernels, nb, init, bandwidths, learn, epochs, batch_size,
                        learning_rate, reg, seed, relative_reg)


def fit_hsicdual(X_train, Y_train, kernels=("gaussian", "laplacian"), number_bandwidths=10,
                 init=None, bandwidths=None, learn=True, epochs=1000, batch_size=100,
                 learning_rate=5e-4, reg=1e-8, seed=42, relative_reg=False) -> DualModel:
    """Training phase of HSIC-DUAL on paired training samples (rows of X_train and Y_train)."""
    X = _as_float_2d("X_train", X_train); Y = _as_float_2d("Y_train", Y_train)
    if X.shape[0] != Y.shape[0]:
        raise ValueError("HSIC-DUAL needs X_train and Y_train with the same number of rows")
    if X.shape[0] < 8:
        raise ValueError("need at least 8 training rows (4 quadruples)")
    kernels, nb, init = _check_common(kernels, number_bandwidths, init, reg)
    _pos_int("epochs", epochs, 0); _pos_int("batch_size", batch_size, 4)
    if not learning_rate > 0:
        raise ValueError("learning_rate must be positive")
    return _fit_problem("hsic", X, Y, kernels, nb, init, bandwidths, learn, epochs, batch_size,
                        learning_rate, reg, seed, relative_reg)


def _test(model: DualModel, A, B_, alpha, n_bootstrap, seed, covariance, return_details):
    if covariance not in ("train", "test"):
        raise ValueError("covariance must be 'train' or 'test'")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    Bn = _pos_int("n_bootstrap", n_bootstrap)
    seed = _check_seed(seed)
    if model.dims and (A.shape[1],) + ((B_.shape[1],) if model.problem == "hsic" else ()) != model.dims:
        raise ValueError(f"test data has feature dimensions {(A.shape[1], B_.shape[1])[:len(model.dims)]} but the "
                         f"model was trained on {model.dims}")
    ss = np.random.SeedSequence(seed)
    rs_eps, rs_null = (np.random.RandomState(int(s.generate_state(1)[0])) for s in ss.spawn(2))
    if model.problem == "mmd":
        if A.shape != B_.shape:
            raise ValueError("MMD-DUAL needs X_test and Y_test of the same shape")
        n = A.shape[0]
        Z = np.vstack([A, B_]); D = (cdist(Z, Z), Z)
        mats = model.mats or (None,) * len(model.names)
        H = _stack_mmd(np, D[0], model.names, model.bandwidths, n, Z=Z, mats=mats)
    else:
        if A.shape[0] != B_.shape[0]:
            raise ValueError("HSIC-DUAL needs X_test and Y_test with the same number of rows")
        n = A.shape[0] // 2
        A, B_ = A[:2 * n], B_[:2 * n]
        D = (cdist(A, A), cdist(B_, B_))
        H = _stack_hsic(np, D[0], D[1], model.names, model.bandwidths, n)
    if n < 2:
        raise ValueError("too few test samples")
    c = len(model.names)
    U = _U(np, H)
    eps = rs_eps.choice([-1.0, 1.0], size=(n, Bn))
    Ub = np.stack([np.sum(eps * (H[k] @ eps), axis=0) for k in range(c)]) / (n * (n - 1))   # (c, B)
    if covariance == "train":
        L = model.L
    else:
        Dn = _null_D(model.problem, D, n, rs_null)
        L = _inv_sqrt(_sigma(np, _train_stack(model.problem, model.names, model.bandwidths, Dn, n,
                                             model.mats or (None,) * len(model.names)), model.reg,
                              model.relative_reg))
    half, half_b = L @ U, L @ Ub
    F = (_sgn(half) == model.F)
    Fb = (_sgn(half_b) == model.F[:, None])
    T = n ** 2 * float(np.sum((F * half) ** 2))
    Tb = n ** 2 * np.sum((Fb * half_b) ** 2, axis=0)
    allT = np.append(Tb, T)
    k = int(np.ceil((Bn + 1) * (1 - alpha))) - 1
    thr = float(np.sort(allT)[k])
    reject = int(T > thr)
    if not return_details:
        return reject
    return reject, {"statistic": T, "threshold": thr, "p_value": float((1 + np.sum(Tb >= T)) / (Bn + 1)),
                    "selected": F, "U": U, "U_train": model.U, "bandwidth": model.bandwidths,
                    "kernel": list(model.names), "bootstrap_statistics": Tb,
                    "T_unselected": n ** 2 * float(np.sum(half ** 2)), "train_info": model.info}


def test_mmddual(model: DualModel, X_test, Y_test, alpha=0.05, n_bootstrap=1000, seed=42,
                 covariance="train", return_details=False):
    """Testing phase of MMD-DUAL for a model from :func:`fit_mmddual`. Returns 1 to reject H0."""
    if model.problem != "mmd":
        raise ValueError("model was trained for HSIC-DUAL")
    return _test(model, _as_float_2d("X_test", X_test), _as_float_2d("Y_test", Y_test), alpha,
                 n_bootstrap, seed, covariance, return_details)


def test_hsicdual(model: DualModel, X_test, Y_test, alpha=0.05, n_bootstrap=1000, seed=42,
                  covariance="train", return_details=False):
    """Testing phase of HSIC-DUAL for a model from :func:`fit_hsicdual`. Returns 1 to reject H0."""
    if model.problem != "hsic":
        raise ValueError("model was trained for MMD-DUAL")
    return _test(model, _as_float_2d("X_test", X_test), _as_float_2d("Y_test", Y_test), alpha,
                 n_bootstrap, seed, covariance, return_details)


def _split(n, train_fraction, seed):
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be in (0, 1)")
    perm = np.random.RandomState(seed).permutation(n)
    k = int(round(n * train_fraction))
    return perm[:k], perm[k:]


def mmddual(X, Y, alpha=0.05, train_fraction=0.5, n_bootstrap=1000, covariance="train", seed=42,
            return_details=False, **fit_kwargs):
    """MMD-DUAL two-sample test: split, learn kernels on the training part, test on the rest.

    X, Y must have the same number of samples. ``fit_kwargs`` are those of :func:`fit_mmddual`
    (``learn=False`` runs without JAX and keeps the initial bandwidths).
    """
    X = _as_float_2d("X", X); Y = _as_float_2d("Y", Y)
    if X.shape != Y.shape:
        raise ValueError("MMD-DUAL needs X and Y of the same shape")
    seed = _check_seed(seed)
    tr, te = _split(X.shape[0], train_fraction, seed)
    model = fit_mmddual(X[tr], Y[tr], seed=seed, **fit_kwargs)
    return test_mmddual(model, X[te], Y[te], alpha=alpha, n_bootstrap=n_bootstrap, seed=seed + 1,
                        covariance=covariance, return_details=return_details)


def hsicdual(X, Y, alpha=0.05, train_fraction=0.5, n_bootstrap=1000, covariance="train", seed=42,
             return_details=False, **fit_kwargs):
    """HSIC-DUAL independence test on paired samples (rows of X and Y).

    Each split uses ``2 * (rows // 2)`` rows: with an odd number of rows the last one is dropped.
    A user-supplied ``bandwidths`` list is used for both the X and the Y kernel of each type.
    """
    X = _as_float_2d("X", X); Y = _as_float_2d("Y", Y)
    if X.shape[0] != Y.shape[0]:
        raise ValueError("HSIC-DUAL needs X and Y with the same number of rows")
    seed = _check_seed(seed)
    tr, te = _split(X.shape[0], train_fraction, seed)
    model = fit_hsicdual(X[tr], Y[tr], seed=seed, **fit_kwargs)
    return test_hsicdual(model, X[te], Y[te], alpha=alpha, n_bootstrap=n_bootstrap, seed=seed + 1,
                         covariance=covariance, return_details=return_details)
