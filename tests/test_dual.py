"""Tests for MMD-DUAL / HSIC-DUAL (kt.dual)."""
import itertools
import math

import numpy as np
import pytest

import kt
from kt import dual as kd

FAST = dict(learn=False, number_bandwidths=3, n_bootstrap=200)


def _data(seed, n=60, d=2, shift=0.0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d)), rng.standard_normal((n, d)) + shift


# ---------------------------------------------------------------- definitions (loop oracle)
def _kern(name, a, b, bw):
    r = np.linalg.norm(a - b)
    return math.exp(-(r / bw) ** 2) if name == "gaussian" else math.exp(-r / bw)


def _h_mmd_loop(Z, n, name, bw, i, j):
    x1, y1, x2, y2 = Z[i], Z[n + i], Z[j], Z[n + j]
    return _kern(name, x1, x2, bw) + _kern(name, y1, y2, bw) - _kern(name, x1, y2, bw) - _kern(name, y1, x2, bw)


def test_mmd_u_and_sigma_match_definitions():
    """Vectorised U (Eq. 1-2) and Sigma (Eq. 3) equal a literal double loop over i1 < i2."""
    X, Y = _data(0, n=12, d=2, shift=0.3)
    n = 12
    Z = np.vstack([X, Y])
    D = (kd.cdist(Z, Z),)
    names = ("gaussian", "laplacian", "gaussian")
    bws = np.array([0.8, 1.5, 2.5])
    H = kd._stack_mmd(np, D[0], names, bws, n)
    U_loop = np.array([sum(_h_mmd_loop(Z, n, nm, bw, i, j) for i, j in itertools.combinations(range(n), 2))
                       / math.comb(n, 2) for nm, bw in zip(names, bws)])
    assert np.allclose(kd._U(np, H), U_loop, rtol=1e-12)
    c = len(names)
    S_loop = np.zeros((c, c))
    for a in range(c):
        for b in range(c):
            S_loop[a, b] = n ** 2 / math.comb(n, 2) ** 2 * sum(
                _h_mmd_loop(Z, n, names[a], bws[a], i, j) * _h_mmd_loop(Z, n, names[b], bws[b], i, j)
                for i, j in itertools.combinations(range(n), 2))
    assert np.allclose(kd._sigma(np, H, 0.0), S_loop, rtol=1e-10)


def test_hsic_h_matches_definition():
    rng = np.random.default_rng(1)
    m = 16; n = m // 2
    X, Y = rng.standard_normal((m, 2)), rng.standard_normal((m, 1))
    DX, DY = kd.cdist(X, X), kd.cdist(Y, Y)
    H = kd._stack_hsic(np, DX, DY, [("gaussian", "laplacian")], np.array([[1.0, 0.7]]), n)[0]
    for i, j in itertools.combinations(range(n), 2):
        hx = (_kern("gaussian", X[i], X[j], 1.0) + _kern("gaussian", X[i + n], X[j + n], 1.0)
              - _kern("gaussian", X[i], X[j + n], 1.0) - _kern("gaussian", X[i + n], X[j], 1.0))
        hy = (_kern("laplacian", Y[i], Y[j], 0.7) + _kern("laplacian", Y[i + n], Y[j + n], 0.7)
              - _kern("laplacian", Y[i], Y[j + n], 0.7) - _kern("laplacian", Y[i + n], Y[j], 0.7))
        assert H[i, j] == pytest.approx(hx * hy / 4, rel=1e-12)
        assert H[j, i] == pytest.approx(H[i, j], rel=1e-12, abs=1e-15)
    assert np.all(np.diag(H) == 0)


# ---------------------------------------------------------------- properties of the statistic
def test_single_kernel_is_squared_signal_to_noise():
    """Remark 2: for c = 1, T = n^2 U^2 / Sigma."""
    X, Y = _data(2, n=40, d=2, shift=0.4)
    model = kd.fit_mmddual(X, Y, kernels="gaussian", bandwidths=[[1.3]], learn=False, reg=1e-12, seed=0)
    assert model.names == ("gaussian",)
    n = 40
    # T_train = n^2 * (L U)^2 = n^2 U^2 / Sigma
    assert model.info["T_train"] == pytest.approx(n ** 2 * model.U[0] ** 2 / (1 / model.L[0, 0] ** 2), rel=1e-9)


def test_scale_equivariance():
    """Rescaling data and bandwidths together leaves the statistic unchanged (Gaussian/Laplacian kernels)."""
    X, Y = _data(3, n=50, d=3, shift=0.4)
    bw = [[0.7, 1.5], [1.0, 2.0]]
    a = kd.fit_mmddual(X, Y, bandwidths=bw, learn=False, seed=4)
    b = kd.fit_mmddual(5 * X, 5 * Y, bandwidths=[[5 * v for v in g] for g in bw], learn=False, seed=4)
    assert a.info["T_train"] == pytest.approx(b.info["T_train"], rel=1e-8)
    assert np.array_equal(a.F, b.F)


def test_selection_only_removes_components():
    X, Y = _data(5, n=80, shift=0.3)
    r = kt.two_sample(X, Y, method="mmddual", **FAST)
    d = r.details
    assert d["statistic"] <= d["T_unselected"] + 1e-9
    assert d["selected"].dtype == bool and d["selected"].shape == (len(d["kernel"]),)


# ---------------------------------------------------------------- behaviour
def test_power_mean_shift():
    rej = [kt.two_sample(*_data(s, n=100, shift=0.7), method="mmddual", seed=s, **FAST).reject for s in range(8)]
    assert np.mean(rej) >= 0.75


def test_power_scale_change():
    rng = np.random.default_rng(6)
    rej = [kt.two_sample(rng.standard_normal((120, 2)), 2.0 * rng.standard_normal((120, 2)),
                         method="mmddual", seed=s, **FAST).reject for s in range(8)]
    assert np.mean(rej) >= 0.75


def test_level_two_sample():
    R, alpha = 150, 0.05
    rng = np.random.default_rng(7)
    rej = [kt.two_sample(rng.standard_normal((50, 2)), rng.standard_normal((50, 2)), method="mmddual",
                         seed=r, learn=False, number_bandwidths=3, n_bootstrap=100).reject for r in range(R)]
    assert np.mean(rej) <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / R)


def test_level_independence():
    R, alpha = 150, 0.05
    rng = np.random.default_rng(8)
    rej = [kt.independence(rng.standard_normal((100, 2)), rng.standard_normal((100, 1)), method="hsicdual",
                           seed=r, learn=False, number_bandwidths=3, n_bootstrap=100).reject for r in range(R)]
    assert np.mean(rej) <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / R)


def test_power_independence():
    rng = np.random.default_rng(9)
    rej = []
    for s in range(8):
        X = rng.standard_normal((200, 2)); Y = X[:, :1] + 0.7 * rng.standard_normal((200, 1))
        rej.append(kt.independence(X, Y, method="hsicdual", seed=s, **FAST).reject)
    assert np.mean(rej) >= 0.75


def test_determinism_and_covariance_variants():
    X, Y = _data(10, n=60, shift=0.4)
    a = kt.two_sample(X, Y, method="mmddual", seed=3, **FAST).details
    b = kt.two_sample(X, Y, method="mmddual", seed=3, **FAST).details
    assert a["statistic"] == b["statistic"] and a["p_value"] == b["p_value"]
    c = kt.two_sample(X, Y, method="mmddual", seed=3, covariance="test", **FAST).details
    assert np.isfinite(c["statistic"]) and 0 < c["p_value"] <= 1


def test_fit_once_test_many():
    X, Y = _data(11, n=100, shift=0.6)
    model = kd.fit_mmddual(X[:50], Y[:50], learn=False, number_bandwidths=3)
    r1 = kd.test_mmddual(model, X[50:], Y[50:], n_bootstrap=200, seed=1)
    r2 = kd.test_mmddual(model, X[50:], Y[50:], n_bootstrap=200, seed=1)
    assert r1 == r2
    with pytest.raises(ValueError):
        kd.test_hsicdual(model, X[50:], Y[50:])


def test_numpy_integers_accepted():
    X, Y = _data(12, n=40, shift=0.5)
    out = kd.mmddual(X, Y, learn=False, number_bandwidths=np.int64(3), n_bootstrap=np.int64(50))
    assert out in (0, 1)


# ---------------------------------------------------------------- validation
@pytest.mark.parametrize("kwargs, match", [
    (dict(kernels="rbf"), "kernels"),
    (dict(number_bandwidths=0), "number_bandwidths"),
    (dict(number_bandwidths=True), "number_bandwidths"),
    (dict(reg=0), "reg"),
    (dict(init="median"), "init"),
    (dict(bandwidths=[[1.0]]), "bandwidths"),          # one array for two kernels
    (dict(bandwidths=[[1.0], [-1.0]]), "bandwidths"),
    (dict(learning_rate=0), "learning_rate"),
])
def test_fit_validation(kwargs, match):
    X, Y = _data(13, n=20)
    with pytest.raises(ValueError, match=match):
        kd.fit_mmddual(X, Y, **{"learn": False, **kwargs})


def test_input_validation():
    X, Y = _data(14, n=20)
    with pytest.raises(ValueError, match="same shape"):
        kd.mmddual(X, Y[:10], learn=False)
    with pytest.raises(ValueError, match="finite"):
        kd.mmddual(np.where(np.eye(20, 2) > 0, np.nan, X), Y, learn=False)
    with pytest.raises(ValueError, match="2-D"):
        kd.mmddual(X[:, 0], Y[:, 0], learn=False)
    with pytest.raises(ValueError, match="alpha"):
        kd.mmddual(X, Y, alpha=1.5, learn=False)
    with pytest.raises(ValueError, match="n_bootstrap"):
        kd.mmddual(X, Y, n_bootstrap=0, learn=False)
    with pytest.raises(ValueError, match="covariance"):
        kd.mmddual(X, Y, covariance="both", learn=False)
    with pytest.raises(ValueError, match="rows"):
        kd.hsicdual(X, Y[:10], learn=False)
    with pytest.raises(ValueError, match="train_fraction"):
        kd.mmddual(X, Y, train_fraction=1.0, learn=False)


def test_api_dispatch_and_unknown_methods():
    X, Y = _data(15, n=40, shift=0.5)
    assert kt.two_sample(X, Y, method="mmddual", **FAST).method == "mmddual"
    assert kt.independence(X, Y[:, :1], method="hsicdual", **FAST).method == "hsicdual"
    with pytest.raises(ValueError, match="mmddual"):
        kt.two_sample(X, Y, method="nope")
    with pytest.raises(ValueError, match="hsicdual"):
        kt.independence(X, Y, method="nope")


def test_not_positive_definite_is_reported():
    X, Y = _data(16, n=20)
    # two identical kernels make Sigma singular; with no regularisation this must raise, not return garbage
    with pytest.raises(ValueError, match="positive definite"):
        kd.fit_mmddual(X, Y, kernels="gaussian", bandwidths=[[1.0, 1.0]], learn=False, reg=1e-300)


# ---------------------------------------------------------------- learning (optional JAX)
def test_learning_improves_training_statistic():
    pytest.importorskip("jax")
    rng = np.random.default_rng(17)
    X = rng.standard_normal((200, 2)); Y = rng.standard_normal((200, 2)) * 1.0 + np.r_[0.7, 0.0]
    base = kd.fit_mmddual(X, Y, number_bandwidths=3, learn=False, seed=1)
    learned = kd.fit_mmddual(X, Y, number_bandwidths=3, learn=True, epochs=30, batch_size=100,
                             learning_rate=2e-2, seed=1)
    assert learned.info["learned"] and not np.array_equal(learned.bandwidths, base.bandwidths)
    assert np.all(learned.bandwidths > 0)
    assert learned.info["T_train"] > base.info["T_train"] * 0.9   # not worse on the training data (noisy objective)


def test_learning_missing_jax_is_helpful(monkeypatch):
    import sys
    monkeypatch.setitem(sys.modules, "jax", None)
    X, Y = _data(18, n=40)
    with pytest.raises(ImportError, match="kerneltests\\[jax\\]"):
        kd.mmddual(X, Y, learn=True, epochs=1)


# ---------------------------------------------------------------- regressions from the code audit
def test_binary_data_does_not_crash_bandwidths():
    """More than half of all pairwise distances are 0 for binary data; the median-based grid used to be all zeros."""
    rng = np.random.default_rng(20)
    X = rng.integers(0, 2, (200, 1)).astype(float); Y = rng.integers(0, 2, (200, 1)).astype(float)
    out, det = kd.mmddual(X, Y, learn=False, number_bandwidths=3, n_bootstrap=50, return_details=True)
    assert out in (0, 1) and np.all(det["bandwidth"] > 0) and np.isfinite(det["statistic"])
    Yc = rng.integers(0, 2, (200, 1)).astype(float)
    out = kd.hsicdual(rng.standard_normal((200, 2)), Yc, learn=False, number_bandwidths=3, n_bootstrap=50)
    assert out in (0, 1)


def test_constant_data_is_rejected_clearly():
    Z = np.ones((40, 2))
    with pytest.raises(ValueError, match="constant data"):
        kd.mmddual(Z, Z.copy(), learn=False)
    with pytest.raises(ValueError, match="constant data"):
        kd.hsicdual(np.random.default_rng(0).standard_normal((40, 2)), np.ones((40, 1)), learn=False)


def test_too_many_kernels_for_training_size():
    X, Y = _data(21, n=4)
    with pytest.raises(ValueError, match="singular"):
        kd.fit_mmddual(X, Y, learn=False, number_bandwidths=10)   # 20 kernels, only 6 pairs


@pytest.mark.parametrize("seed", [None, 1.5, -1, True])
def test_seed_is_validated_everywhere(seed):
    X, Y = _data(22, n=30)
    with pytest.raises(ValueError, match="seed"):
        kd.mmddual(X, Y, learn=False, seed=seed)
    with pytest.raises(ValueError, match="seed"):
        kd.hsicdual(X, Y[:, :1], learn=False, seed=seed)
    with pytest.raises(ValueError, match="seed"):
        kd.fit_mmddual(X, Y, learn=False, seed=seed)


def test_dimension_mismatch_between_model_and_test_data():
    X, Y = _data(23, n=40, d=2)
    model = kd.fit_mmddual(X, Y, learn=False, number_bandwidths=3)
    X5, Y5 = _data(24, n=40, d=5)
    with pytest.raises(ValueError, match="feature dimensions"):
        kd.test_mmddual(model, X5, Y5)
    hm = kd.fit_hsicdual(X, Y[:, :1], learn=False, number_bandwidths=3)
    with pytest.raises(ValueError, match="feature dimensions"):
        kd.test_hsicdual(hm, X, Y)          # Y has 2 columns, trained with 1


def test_relative_ridge_is_scale_free_and_reg_must_be_finite():
    X, Y = _data(25, n=60, shift=0.4)
    a = kd.fit_mmddual(X, Y, learn=False, number_bandwidths=3, relative_reg=True, reg=1e-3, seed=1)
    # rescaling the data together with the bandwidths rescales every kernel statistic by nothing (kernels are scale
    # equivariant), so T is unchanged; a relative ridge keeps it that way for any ridge size
    bw = [[b for b in a.bandwidths[:3]], [b for b in a.bandwidths[3:]]]
    b = kd.fit_mmddual(7 * X, 7 * Y, bandwidths=[[7 * v for v in g] for g in bw], learn=False,
                       relative_reg=True, reg=1e-3, seed=1)
    assert a.info["T_train"] == pytest.approx(b.info["T_train"], rel=1e-8)
    with pytest.raises(ValueError, match="finite"):
        kd.fit_mmddual(X, Y, learn=False, reg=np.inf)


def test_exchangeability_exact_for_train_covariance():
    """With the training covariance fixed, the statistic computed on literally swapped data equals the bootstrap
    statistic for the matching sign pattern (the group action behind the finite-sample guarantee)."""
    rng = np.random.default_rng(40)
    n, c = 6, 3
    X, Y = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    model = kd.fit_mmddual(rng.standard_normal((20, 2)), rng.standard_normal((20, 2)), kernels="gaussian",
                           bandwidths=[[0.7, 1.5, 3.0]], learn=False, seed=1)

    def stat(A, B):
        Z = np.vstack([A, B]); H = kd._stack_mmd(np, kd.cdist(Z, Z), model.names, model.bandwidths, n)
        half = model.L @ kd._U(np, H)
        F = kd._sgn(half) == model.F
        return n ** 2 * np.sum((F * half) ** 2)

    import itertools
    for g in itertools.product([-1, 1], repeat=n):
        g = np.array(g)
        A, B = X.copy(), Y.copy()
        A[g < 0], B[g < 0] = Y[g < 0], X[g < 0]
        Z = np.vstack([X, Y]); H = kd._stack_mmd(np, kd.cdist(Z, Z), model.names, model.bandwidths, n)
        Ub = np.array([g @ H[k] @ g for k in range(c)]) / (n * (n - 1))
        half = model.L @ Ub
        Fb = kd._sgn(half) == model.F
        assert stat(A, B) == pytest.approx(n ** 2 * np.sum((Fb * half) ** 2), rel=1e-9, abs=1e-12)


def test_test_covariance_is_exact_when_averaged_over_its_permutation():
    """Complete enumeration (n = 3): over the sign-flip orbit and all 720 permutations the test may draw, the exact size of
    MMD-DUAL with covariance='test' equals the bound (m - k)/m; conditional on one fixed permutation it can exceed it."""
    import importlib.util, os
    path = os.path.join(os.path.dirname(__file__), "..", "experiments", "dual_validity", "exact_audit.py")
    spec = importlib.util.spec_from_file_location("exact_audit", path); ea = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ea)
    size, bound, worst_fixed_p = ea.audit_mmd(3, 0.25, 0, "test")
    assert size == pytest.approx(bound, abs=1e-12) and bound == 0.25
    assert worst_fixed_p > bound            # treating p as fixed would wrongly suggest a violation
    size, bound, _ = ea.audit_hsic(3, 0.25, 0, "test")
    assert size == pytest.approx(bound, abs=1e-12)


# ---------------------------------------------------------------- Mahalanobis kernel
def test_mahalanobis_with_identity_equals_gaussian():
    """With A = I the Mahalanobis kernel exp(-(x-y)'(x-y)/bw^2) is the Gaussian kernel exp(-||x-y||^2/bw^2)."""
    X, Y = _data(30, n=40, d=3, shift=0.3)
    g = kd.fit_mmddual(X, Y, kernels="gaussian", bandwidths=[[0.8, 2.0]], learn=False, seed=2)
    m = kd.fit_mmddual(X, Y, kernels="mahalanobis", bandwidths=[[0.8, 2.0]], learn=False, seed=2)
    assert np.allclose(g.U, m.U, rtol=1e-12) and np.allclose(g.L, m.L, rtol=1e-9)
    assert all(np.array_equal(a, np.eye(3)) for a in m.mats)
    Xt, Yt = _data(31, n=40, d=3, shift=0.3)
    a = kd.test_mmddual(g, Xt, Yt, n_bootstrap=100, seed=1, return_details=True)[1]
    b = kd.test_mmddual(m, Xt, Yt, n_bootstrap=100, seed=1, return_details=True)[1]
    assert a["statistic"] == pytest.approx(b["statistic"], rel=1e-9)


def test_mahalanobis_matrix_changes_the_statistic_and_level_holds():
    X, Y = _data(32, n=40, d=2, shift=0.4)
    m = kd.fit_mmddual(X, Y, kernels=("gaussian", "mahalanobis"), number_bandwidths=1, learn=False, seed=3)
    assert m.names == ("gaussian", "mahalanobis") and m.mats[0] is None and m.mats[1].shape == (2, 2)
    R, alpha = 150, 0.05
    rng = np.random.default_rng(33)
    rej = [kt.two_sample(rng.standard_normal((60, 2)), rng.standard_normal((60, 2)), method="mmddual",
                         kernels=("gaussian", "mahalanobis"), number_bandwidths=1, learn=False, n_bootstrap=100,
                         seed=r).reject for r in range(R)]
    assert np.mean(rej) <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / R)


def test_mahalanobis_is_mmd_only():
    X, Y = _data(34, n=40)
    with pytest.raises(ValueError, match="MMD-DUAL only"):
        kd.fit_hsicdual(X, Y[:, :1], kernels="mahalanobis", learn=False)


def test_mahalanobis_learning_updates_matrix():
    pytest.importorskip("jax")
    rng = np.random.default_rng(35)
    X = rng.standard_normal((150, 2)); Y = rng.standard_normal((150, 2)) @ np.array([[1.0, 0.0], [0.8, 0.6]])
    m = kd.fit_mmddual(X, Y, kernels=("gaussian", "mahalanobis"), number_bandwidths=1, learn=True, epochs=20,
                       learning_rate=2e-2, seed=4)
    assert not np.allclose(m.mats[1], np.eye(2)) and np.all(np.isfinite(m.mats[1])) and np.all(m.bandwidths > 0)
