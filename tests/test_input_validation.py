import numpy as np
import pytest
from kt.agginc import agginc
from kt.ksdagg import ksdagg
from kt.mmdagg import mmdagg
from kt.mmdfuse import mmdfuse


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_two_sample_methods_reject_nonfinite_samples(bad):
    X = np.zeros((8, 1))
    Y = np.ones((8, 1))
    X[0, 0] = bad
    calls = (
        lambda: mmdagg(X, Y, B1=10, B2=10),
        lambda: mmdfuse(X, Y, number_permutations=10),
        lambda: agginc("mmd", X, Y, R=5, B1=10, B2=10),
    )
    for call in calls:
        with pytest.raises(ValueError, match="finite"):
            call()


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_ksdagg_rejects_nonfinite_samples_and_scores(bad):
    X = np.zeros((8, 1))
    score = np.zeros_like(X)
    X[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        ksdagg(X, score, B1=10, B2=10)
    X[0, 0] = 0
    score[0, 0] = bad
    with pytest.raises(ValueError, match="finite"):
        ksdagg(X, score, B1=10, B2=10)
    with pytest.raises(ValueError, match="finite"):
        agginc("ksd", X, score, R=5, B1=10, B2=10)


def test_methods_reject_zero_feature_arrays():
    X = np.empty((8, 0))
    calls = (
        lambda: mmdagg(X, X),
        lambda: mmdfuse(X, X),
        lambda: agginc("mmd", X, X),
        lambda: agginc("ksd", X, X),
        lambda: ksdagg(X, X),
    )
    for call in calls:
        with pytest.raises(ValueError, match="at least one feature"):
            call()


def test_numpy_integers_accepted_and_bools_rejected():
    """Integer arguments may be NumPy integers (e.g. from np.arange or a config file) and give identical results; bools are rejected."""
    import numpy as np
    from kt.mmdagg import mmdagg
    from kt.ksdagg import ksdagg
    from kt.mmdfuse import mmdfuse
    rng = np.random.default_rng(0)
    X, Y = rng.standard_normal((30, 2)), rng.standard_normal((30, 2)) + 0.5
    a = mmdagg(X, Y, number_bandwidths=np.int64(4), B1=np.int64(60), B2=np.int64(60), B3=np.int64(10), return_details=True)[1]
    b = mmdagg(X, Y, number_bandwidths=4, B1=60, B2=60, B3=10, return_details=True)[1]
    assert np.array_equal(a["mmd"], b["mmd"]) and np.array_equal(a["quantile"], b["quantile"])
    assert ksdagg(X, -X, number_bandwidths=np.int32(3), B1=np.int64(50), B2=np.int64(50), B3=np.int64(10)) in (0, 1)
    assert mmdfuse(X, Y, number_bandwidths=np.int64(3), number_permutations=np.int64(50)) in (0, 1)
    for bad in (True, np.bool_(True)):
        with pytest.raises(ValueError):
            mmdagg(X, Y, B1=bad)
