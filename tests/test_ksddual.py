"""Tests for the experimental KSD-DUAL (kt.ksddual)."""
import numpy as np
import pytest

import kt
from kt import ksddual as kk
from kt.ksdagg import _stein_imq

FAST = dict(learn=False, number_bandwidths=4, n_bootstrap=200)
pytestmark = pytest.mark.filterwarnings("ignore:KSD-DUAL is experimental")


def _gof(seed, n=120, d=2, shift=0.0, scale=1.0):
    X = np.random.default_rng(seed).standard_normal((n, d)) * scale + shift
    return X, -X            # model N(0, I): score -x


def test_stein_stack_matches_ksdagg():
    X, S = _gof(0, n=30, d=3, shift=0.2)
    bws = np.array([0.5, 1.0, 2.0])
    mine = kk._stein_stack(np, kk._stein_parts(X, S), bws, 3)
    ref = np.stack(list(_stein_imq(X, S, bws)))
    assert np.allclose(mine, ref, rtol=1e-9, atol=1e-12)


def test_power_and_level():
    rej = [kt.goodness_of_fit(*_gof(s, shift=0.5), method="ksddual", seed=s, **FAST).reject for s in range(8)]
    assert np.mean(rej) >= 0.75
    R, alpha = 120, 0.05
    null = [kt.goodness_of_fit(*_gof(1000 + r, n=80), method="ksddual", seed=r, learn=False,
                               number_bandwidths=4, n_bootstrap=100).reject for r in range(R)]
    assert np.mean(null) <= alpha + 3 * np.sqrt(alpha * (1 - alpha) / R)


def test_details_determinism_and_dispatch():
    X, S = _gof(2, shift=0.4)
    a = kt.goodness_of_fit(X, S, method="ksddual", seed=3, **FAST)
    b = kt.goodness_of_fit(X, S, method="ksddual", seed=3, **FAST)
    assert a.details["statistic"] == b.details["statistic"] and a.method == "ksddual"
    assert a.details["train_info"]["experimental"] is True
    assert a.details["statistic"] <= a.details["T_unselected"] + 1e-9


@pytest.mark.parametrize("kwargs, match", [
    (dict(number_bandwidths=1), "number_bandwidths"),
    (dict(bandwidths=[-1.0, 1.0]), "bandwidths"),
    (dict(reg=0), "reg"),
])
def test_validation(kwargs, match):
    X, S = _gof(4, n=20)
    with pytest.raises(ValueError, match=match):
        kk.fit_ksddual(X, S, **{"learn": False, **kwargs})
    with pytest.raises(ValueError, match="same shape"):
        kk.ksddual(X, S[:10], learn=False)
    with pytest.raises(ValueError, match="trained"):
        model = kt.dual.fit_mmddual(X, X + 1, learn=False)
        kk.test_ksddual(model, X, S)


def test_learning_runs_with_jax():
    pytest.importorskip("jax")
    X, S = _gof(5, n=160, shift=0.5)
    m = kk.fit_ksddual(X, S, number_bandwidths=4, learn=True, epochs=15, learning_rate=2e-2, seed=1)
    assert m.info["learned"] and np.all(m.bandwidths > 0) and np.all(np.isfinite(m.L))


def test_ksddual_seed_and_dimension_checks():
    X, S = _gof(30, n=40)
    with pytest.raises(ValueError, match="seed"):
        kk.ksddual(X, S, learn=False, seed=None)
    model = kk.fit_ksddual(X, S, number_bandwidths=3, learn=False)
    X5, S5 = _gof(31, n=40, d=5)
    with pytest.raises(ValueError, match="features"):
        kk.test_ksddual(model, X5, S5)


def test_ksddual_warns_it_is_experimental_and_has_safe_defaults():
    import inspect
    X, S = _gof(50, n=40)
    with pytest.warns(UserWarning, match="experimental"):
        model = kk.fit_ksddual(X, S, learn=False)
    sig = inspect.signature(kk.fit_ksddual).parameters
    assert sig["number_bandwidths"].default == 4 and sig["relative_reg"].default is True and sig["reg"].default == 1e-3
    assert len(model.bandwidths) == 4
