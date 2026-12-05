"""Reproduce the BLOB benchmark of the DUAL paper (Table 2, heuristic initialisation) with kt.

Data: Blob-D exactly as generated in the authors' experiments (3 x 3 grid; P: isotropic blobs with variance 0.03; Q: blob-wise
covariances with correlations -0.026..0.028; the authors' convention Y @ cholesky(Sigma_i) is kept). Null check: both samples
from P. N = number of pairs; MMD-DUAL trains on N pairs and tests on N fresh pairs; MMDAgg and MMD-FUSE get 2N per sample
(the paper's protocol). MMD-DUAL as in the paper: one Gaussian and one Mahalanobis kernel, median bandwidths, learned for 1000
epochs, learning rate 5e-4, batch 100, covariance recomputed on the test data, 500 wild-bootstrap draws.

Paper's Table 2 (mean over 10 seeds x 100 tests), N = 50, 100, 150, 200, 250, 300:
  MMD-DUAL 0.134 0.454 0.750 0.915 0.983 0.998;  MMDAgg 0.124 0.270 0.539 0.764 0.941 0.987;  MMD-FUSE 0.153 0.346 0.673 0.863 0.972 0.998
Usage: python experiments/dual/blob_benchmark.py [--reps 100] [--procs 4]; resumable; writes blob.csv
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import argparse, csv, time, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
NS = [50, 100, 150, 200, 250, 300]
PAPER = {"dual_learned": [0.134, 0.454, 0.750, 0.915, 0.983, 0.998],
         "mmdagg_2N": [0.124, 0.270, 0.539, 0.764, 0.941, 0.987],
         "mmdfuse_2N": [0.153, 0.346, 0.673, 0.863, 0.972, 0.998]}
LOCS = [[0, 0], [0, 1], [0, 2], [1, 0], [1, 1], [1, 2], [2, 0], [2, 1], [2, 2]]


def _covs():
    S = np.zeros((9, 2, 2))
    for i in range(9):
        S[i] = [[0.03, 0.0], [0.0, 0.03]]
        r = -0.02 - 0.002 * i if i < 4 else (0.0 if i == 4 else 0.02 + 0.002 * (i - 5))
        S[i][0, 1] = S[i][1, 0] = r
    return S


COVS = _covs()


def sample_p(N, rng):
    X = rng.multivariate_normal(np.zeros(2), 0.03 * np.eye(2), size=N)
    X[:, 0] += rng.integers(0, 3, N); X[:, 1] += rng.integers(0, 3, N)
    return X


def sample_q(N, rng):
    Y = rng.multivariate_normal(np.zeros(2), np.eye(2), size=N)
    r, c = rng.integers(0, 3, N), rng.integers(0, 3, N)
    for i, (a, b) in enumerate(LOCS):
        idx = (r == a) & (c == b)
        Y[idx] = Y[idx] @ np.linalg.cholesky(COVS[i]) + np.array([a, b], float)
    return Y


def run(job):
    import kt
    import kt.dual  # noqa: F401  (submodule must be imported explicitly)
    N, method, rep = job
    null = method.endswith("_null")
    rng = np.random.default_rng(np.random.SeedSequence([20261205, N, rep, int(null)]))
    Xtr, Xte = sample_p(N, rng), sample_p(N, rng)
    Ytr, Yte = (sample_p(N, rng), sample_p(N, rng)) if null else (sample_q(N, rng), sample_q(N, rng))
    seed = 9000 + rep
    t = time.perf_counter()
    if method.startswith("dual"):
        model = kt.dual.fit_mmddual(Xtr, Ytr, kernels=("gaussian", "mahalanobis"), number_bandwidths=1, init="agg",
                                    learn=not method.startswith("dual_fixed"), epochs=1000, learning_rate=5e-4,
                                    batch_size=100, seed=seed)
        rej = kt.dual.test_mmddual(model, Xte, Yte, n_bootstrap=500, covariance="test", seed=seed + 1)
    else:
        X, Y = np.vstack([Xtr, Xte]), np.vstack([Ytr, Yte])
        if method == "mmdagg_2N":
            rej = kt.two_sample(X, Y, method="mmdagg", B1=500, B2=500, seed=seed).reject
        else:
            rej = kt.two_sample(X, Y, method="mmdfuse", number_permutations=500, seed=seed).reject
    return N, method, rep, int(rej), time.perf_counter() - t


if __name__ == "__main__":
    import kt.dual  # noqa: F401  (fail early if unavailable)
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=100); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    out = os.path.join(HERE, "blob.csv"); done = set()
    if os.path.exists(out):
        with open(out) as f: done = {(int(r["N"]), r["method"], int(r["rep"])) for r in csv.DictReader(f)}
    cells = [(N, m) for N in NS for m in ("dual_learned", "dual_fixed", "mmdagg_2N", "mmdfuse_2N")]
    cells += [(N, "dual_learned_null") for N in (100, 300)]
    jobs = [(N, m, r) for r in range(a.reps) for (N, m) in cells if (N, m, r) not in done]
    print(len(jobs), "jobs", flush=True); new = not os.path.exists(out)
    with open(out, "a", newline="") as f, mp.Pool(a.procs) as pool:
        w = csv.writer(f)
        if new: w.writerow(["N", "method", "rep", "reject", "seconds"])
        for i, row in enumerate(pool.imap_unordered(run, jobs, chunksize=1)):
            w.writerow(row); f.flush()
            if i % 50 == 0: print(f"{i}/{len(jobs)}", flush=True)
