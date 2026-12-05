"""Exhaustive finite-sample size audit of the DUAL tests as implemented in kt.dual (no Monte Carlo anywhere).

For one fixed dataset Z0 we enumerate its whole sign-flip orbit (all g in {-1,+1}^n) and, for the covariance="test"
variant, every permutation p of the 2n pooled points that the test may draw. The randomisation test uses the full set of
2^n sign patterns as its reference set (the B -> infinity version of kt's wild bootstrap) and kt's rejection rule
(reject iff T > the ceil(m(1-alpha))-th smallest of the m = 2^n values). Under H0 the observed data are a uniformly random
member of the orbit, so the average of the rejection indicator over (g, p) IS the exact size conditional on the orbit.

It prints, per dataset: the exact size (average over g and p), the bound (m - k)/m that exactness promises, and the largest
size *conditional on a fixed p* (what one sees if p is wrongly treated as fixed instead of as the test's own randomisation).
Usage: PYTHONPATH=. python experiments/dual_validity/exact_audit.py
"""
import itertools, math, sys
import numpy as np
from scipy.spatial.distance import cdist
from kt import dual as kd

KERNELS = ("gaussian", "gaussian", "laplacian")
BWS = np.array([0.5, 1.5, 1.0])
REG = 1e-8


def sign_patterns(n):
    return np.array(list(itertools.product([-1.0, 1.0], repeat=n)))      # (2^n, n)


def stats_all(H, L, F_tr, n, E):
    """T for every sign pattern (rows of E) applied to the observed h-stack H."""
    U = np.einsum("bi,kij,bj->bk", E, H, E) / (n * (n - 1))             # (2^n, c)
    half = U @ L.T
    sel = kd._sgn(half) == F_tr[None, :]
    return n ** 2 * np.sum((sel * half) ** 2, axis=1)


def reject(T_all, obs_index, alpha):
    m = len(T_all); k = math.ceil(m * (1 - alpha))
    return T_all[obs_index] > np.sort(T_all)[k - 1], (m - k) / m


def audit_mmd(n, alpha, seed, covariance):
    rng = np.random.default_rng(seed)
    X0, Y0 = rng.standard_normal((n, 2)), rng.standard_normal((n, 2))
    Xtr, Ytr = rng.standard_normal((20, 2)), rng.standard_normal((20, 2))
    model = kd.fit_mmddual(Xtr, Ytr, kernels=("gaussian", "laplacian"), bandwidths=[[0.5, 1.5], [1.0]],
                           learn=False, reg=REG, seed=1)
    E = sign_patterns(n); ones = int(np.where((E == 1).all(1))[0][0])
    perms = list(itertools.permutations(range(2 * n))) if covariance == "test" else [None]
    total = 0; count = 0; cond = []
    for p in perms:
        rej_p = 0
        for g in E:
            X, Y = X0.copy(), Y0.copy()
            X[g < 0], Y[g < 0] = Y0[g < 0], X0[g < 0]                   # the observed data are g Z0
            Z = np.vstack([X, Y]); D = cdist(Z, Z)
            H = kd._stack_mmd(np, D, model.names, model.bandwidths, n)
            if covariance == "train":
                L = model.L
            else:
                Dp = D[np.ix_(p, p)]                                      # exactly what kt.dual._null_D does
                L = kd._inv_sqrt(kd._sigma(np, kd._stack_mmd(np, Dp, model.names, model.bandwidths, n), REG))
            r, bound = reject(stats_all(H, L, model.F, n, E), ones, alpha)
            rej_p += int(r)
        cond.append(rej_p / len(E)); total += rej_p; count += len(E)
    return total / count, bound, max(cond)


def audit_hsic(n, alpha, seed, covariance):
    rng = np.random.default_rng(seed)
    X0, Y0 = rng.standard_normal((2 * n, 2)), rng.standard_normal((2 * n, 1))
    model = kd.fit_hsicdual(rng.standard_normal((40, 2)), rng.standard_normal((40, 1)), kernels=("gaussian",),
                            bandwidths=[[0.6, 1.2, 2.4]], learn=False, reg=REG, seed=1)
    E = sign_patterns(n); ones = int(np.where((E == 1).all(1))[0][0])
    perms = list(itertools.permutations(range(2 * n))) if covariance == "test" else [None]
    DY = cdist(Y0, Y0)
    total = 0; count = 0; cond = []
    for p in perms:
        rej_p = 0
        for g in E:
            X = X0.copy(); idx = np.where(g < 0)[0]
            X[idx], X[idx + n] = X0[idx + n], X0[idx]                     # swap x_i and x_{i+n}
            DX = cdist(X, X)
            H = kd._stack_hsic(np, DX, DY, model.names, model.bandwidths, n)
            if covariance == "train":
                L = model.L
            else:
                L = kd._inv_sqrt(kd._sigma(np, kd._stack_hsic(np, DX, DY[np.ix_(p, p)], model.names, model.bandwidths, n), REG))
            r, bound = reject(stats_all(H, L, model.F, n, E), ones, alpha)
            rej_p += int(r)
        cond.append(rej_p / len(E)); total += rej_p; count += len(E)
    return total / count, bound, max(cond)


if __name__ == "__main__":
    print(f"{'test':<6}{'cov':<7}{'n':>3}{'alpha':>7}{'seed':>6}  {'exact size':>11}  {'bound':>8}  {'max size | fixed p':>20}  ok")
    allok = True
    jobs = [("mmd", c, 3, 0.25, s) for c in ("train", "test") for s in range(4)] + \
           [("mmd", "test", 4, 0.125, s) for s in range(2)] + \
           [("hsic", c, 3, 0.25, s) for c in ("train", "test") for s in range(3)]
    for kind, cov, n, alpha, seed in jobs:
        f = audit_mmd if kind == "mmd" else audit_hsic
        size, bound, worst = f(n, alpha, seed, cov)
        ok = size <= bound + 1e-12
        allok &= ok
        print(f"{kind:<6}{cov:<7}{n:>3}{alpha:>7}{seed:>6}  {size:>11.6f}  {bound:>8.4f}  {worst:>20.4f}  {'yes' if ok else 'NO'}", flush=True)
    print("ALL EXACT" if allok else "VIOLATION FOUND")
    sys.exit(0 if allok else 1)
