"""Level and power study of MMD-DUAL / HSIC-DUAL against MMDAgg, MMD-FUSE and HSICAggInc.

Fairness protocol (as in the DUAL paper): DUAL splits each sample into a training half (kernel
learning, covariance, signs) and a testing half; the baselines get *all* samples.
Usage:  python experiments/dual/run.py [--reps 300] [--procs 4] [--out results.csv]
Resumable: rows already in the CSV are skipped. Summarise with summarize.py.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")          # one BLAS thread per worker process
import argparse, csv, itertools, sys, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N = 200            # samples per group (two-sample) / rows (independence: 300)
NI = 300
B = 300            # resamples


def blob(rng, n, rho):
    centers = np.array([[10 * i, 10 * j] for i in range(3) for j in range(3)], float)
    c = centers[rng.integers(0, 9, n)]
    cov = np.array([[1, rho], [rho, 1]], float)
    return c + rng.multivariate_normal([0, 0], cov, size=n)


def make_two_sample(setting, rng):
    if setting == "null_d2":   return rng.standard_normal((N, 2)), rng.standard_normal((N, 2))
    if setting == "null_d5":   return rng.standard_normal((N, 5)), rng.standard_normal((N, 5))
    if setting == "shift_d5":  return rng.standard_normal((N, 5)), rng.standard_normal((N, 5)) + np.r_[0.3, np.zeros(4)]
    if setting == "scale_d5":  return rng.standard_normal((N, 5)), 1.3 * rng.standard_normal((N, 5))
    if setting == "blob_null": return blob(rng, N, 0.0), blob(rng, N, 0.0)
    if setting == "blob_r3":   return blob(rng, N, 0.0), blob(rng, N, 0.3)
    if setting == "blob_r5":   return blob(rng, N, 0.0), blob(rng, N, 0.5)
    raise KeyError(setting)


def make_indep(setting, rng):
    X = rng.standard_normal((NI, 5))
    if setting == "ind_null":   return X, rng.standard_normal((NI, 1))
    if setting == "ind_linear": return X, 0.3 * X[:, :1] + rng.standard_normal((NI, 1))
    if setting == "ind_sine":   return X, np.sin(2 * X[:, :1]) + 0.5 * rng.standard_normal((NI, 1))
    raise KeyError(setting)


TWO = ["null_d2", "null_d5", "shift_d5", "scale_d5", "blob_null", "blob_r3", "blob_r5"]
IND = ["ind_null", "ind_linear", "ind_sine"]
METHODS_TWO = ["mmdagg", "mmdfuse", "mmddual_fixed", "mmddual_learned", "mmddual_testcov"]
METHODS_IND = ["hsicagginc", "hsicdual_fixed", "hsicdual_learned"]


def run_one(job):
    import kt
    setting, method, rep = job
    sid = (TWO + IND).index(setting)
    rng = np.random.default_rng(np.random.SeedSequence([20260101, sid, rep]))
    seed = 1000 + rep
    t = time.perf_counter()
    if setting in TWO:
        X, Y = make_two_sample(setting, rng)
        if method == "mmdagg":
            r = kt.two_sample(X, Y, method="mmdagg", B1=B, B2=B, seed=seed)
        elif method == "mmdfuse":
            r = kt.two_sample(X, Y, method="mmdfuse", number_permutations=B, seed=seed)
        elif method == "mmddual_fixed":
            r = kt.two_sample(X, Y, method="mmddual", learn=False, n_bootstrap=B, seed=seed)
        elif method == "mmddual_learned":
            r = kt.two_sample(X, Y, method="mmddual", learn=True, n_bootstrap=B, seed=seed)
        elif method == "mmddual_testcov":
            r = kt.two_sample(X, Y, method="mmddual", learn=False, covariance="test", n_bootstrap=B, seed=seed)
    else:
        X, Y = make_indep(setting, rng)
        if method == "hsicagginc":
            r = kt.independence(X, Y, method="hsicagginc", seed=seed)
        elif method == "hsicdual_fixed":
            r = kt.independence(X, Y, method="hsicdual", learn=False, n_bootstrap=B, seed=seed)
        elif method == "hsicdual_learned":
            r = kt.independence(X, Y, method="hsicdual", learn=True, n_bootstrap=B, seed=seed)
    return setting, method, rep, int(r.reject), time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results.csv"))
    ap.add_argument("--settings", default="all")
    a = ap.parse_args()
    cells = [(s, m) for s in TWO for m in METHODS_TWO] + [(s, m) for s in IND for m in METHODS_IND]
    if a.settings != "all":
        keep = set(a.settings.split(","))
        cells = [c for c in cells if c[0] in keep]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for row in csv.DictReader(f):
                done.add((row["setting"], row["method"], int(row["rep"])))
    jobs = [(s, m, r) for r in range(a.reps) for (s, m) in cells if (s, m, r) not in done]
    print(f"{len(jobs)} jobs to run ({len(done)} already done)", flush=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, Pool(a.procs) as pool:
        w = csv.writer(f)
        if new:
            w.writerow(["setting", "method", "rep", "reject", "seconds"])
        for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4)):
            w.writerow(row)
            if i % 200 == 0:
                f.flush(); print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
