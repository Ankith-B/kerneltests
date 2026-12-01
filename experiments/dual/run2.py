"""Study v2: DUAL vs aggregated baselines with split-matched baselines and ablations of the number of kernels and ridge.

Design changes after the pilot (experiments/dual/run.py, 27 repetitions, c = 20 kernels, absolute ridge 1e-8) and
after review: (1) baselines also run on the *test half only* (the information DUAL's test sees); (2) DUAL variants with
c = 6 vs 20 kernels and absolute vs relative ridge; (3) BLOB alternatives that are not saturated (rho = 0.7, 0.85);
(4) one results file with all three problems. Resumable; jobs are ordered by repetition so partial runs are balanced.
Usage: python experiments/dual/run2.py [--reps 200] [--procs 4]
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse, csv, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, NI, NK, B = 200, 300, 300, 500


def blob(rng, n, rho):
    centers = np.array([[10 * i, 10 * j] for i in range(3) for j in range(3)], float)
    return centers[rng.integers(0, 9, n)] + rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)


def data(setting, rng):
    d = 2 if setting.endswith("d2") else 5
    if setting in ("null_d2", "null_d5"):  return rng.standard_normal((N, d)), rng.standard_normal((N, d))
    if setting == "shift_d5":              return rng.standard_normal((N, 5)), rng.standard_normal((N, 5)) + np.r_[0.3, np.zeros(4)]
    if setting == "scale_d5":              return rng.standard_normal((N, 5)), 1.3 * rng.standard_normal((N, 5))
    if setting == "blob_null":             return blob(rng, N, 0.0), blob(rng, N, 0.0)
    if setting == "blob_r70":              return blob(rng, N, 0.0), blob(rng, N, 0.7)
    if setting == "blob_r85":              return blob(rng, N, 0.0), blob(rng, N, 0.85)
    X = rng.standard_normal((NI, 5))
    if setting == "ind_null":              return X, rng.standard_normal((NI, 1))
    if setting == "ind_linear":            return X, 0.3 * X[:, :1] + rng.standard_normal((NI, 1))
    if setting == "ind_sine":              return X, np.sin(2 * X[:, :1]) + 0.5 * rng.standard_normal((NI, 1))
    Z = rng.standard_normal((NK, 2 if setting.endswith("d2") else 5))
    if setting in ("gof_null_d2", "gof_null_d5"): return Z, -Z
    if setting == "gof_shift_d5":          return Z + 0.2, -(Z + 0.2)
    if setting == "gof_scale_d5":          return 1.25 * Z, -(1.25 * Z)
    if setting == "gof_t5_d5":
        T = rng.standard_t(5, size=Z.shape) * np.sqrt(3 / 5); return T, -T
    raise KeyError(setting)


FAMILIES = {
    "two": (["null_d2", "null_d5", "shift_d5", "scale_d5", "blob_null", "blob_r70", "blob_r85"],
            ["agg_all", "agg_half", "fuse_all", "fuse_half", "dual_c20_abs", "dual_c6_abs", "dual_c6_rel",
             "dual_c20_rel", "dual_c6_rel_learned"]),
    "ind": (["ind_null", "ind_linear", "ind_sine"],
            ["agginc_all", "agginc_half", "dual_c6_abs", "dual_c6_rel", "dual_c6_rel_learned"]),
    "gof": (["gof_null_d2", "gof_null_d5", "gof_shift_d5", "gof_scale_d5", "gof_t5_d5"],
            ["ksdagg_all", "ksdagg_half", "dual_c10_abs", "dual_c4_rel", "dual_c4_rel_learned"]),
}
ALL_SETTINGS = [s for f in FAMILIES.values() for s in f[0]]


def run_one(job):
    import kt
    setting, method, rep = job
    rng = np.random.default_rng(np.random.SeedSequence([20260303, ALL_SETTINGS.index(setting), rep]))
    X, Y = data(setting, rng)
    seed = 3000 + rep
    t = time.perf_counter()
    half = slice(X.shape[0] // 2, None)
    nb, rel = (3, True) if "c6" in method or "c4" in method else (10, False)
    if "c4" in method: nb = 2
    if "c20" in method: nb = 10
    if "c10" in method: nb = 10
    dual_kw = dict(learn=method.endswith("learned"), n_bootstrap=B, seed=seed, relative_reg=("rel" in method))
    if "rel" in method: dual_kw["reg"] = 1e-3
    if setting in FAMILIES["two"][0]:
        if method == "agg_all":    r = kt.two_sample(X, Y, method="mmdagg", B1=B, B2=B, seed=seed)
        elif method == "agg_half": r = kt.two_sample(X[half], Y[half], method="mmdagg", B1=B, B2=B, seed=seed)
        elif method == "fuse_all": r = kt.two_sample(X, Y, method="mmdfuse", number_permutations=B, seed=seed)
        elif method == "fuse_half": r = kt.two_sample(X[half], Y[half], method="mmdfuse", number_permutations=B, seed=seed)
        else: r = kt.two_sample(X, Y, method="mmddual", number_bandwidths=nb, **dual_kw)
    elif setting in FAMILIES["ind"][0]:
        if method == "agginc_all":    r = kt.independence(X, Y, method="hsicagginc", seed=seed)
        elif method == "agginc_half": r = kt.independence(X[half], Y[half], method="hsicagginc", seed=seed)
        else: r = kt.independence(X, Y, method="hsicdual", number_bandwidths=nb, **dual_kw)
    else:
        if method == "ksdagg_all":    r = kt.goodness_of_fit(X, Y, method="ksdagg", B1=B, B2=B, seed=seed)
        elif method == "ksdagg_half": r = kt.goodness_of_fit(X[half], Y[half], method="ksdagg", B1=B, B2=B, seed=seed)
        else: r = kt.goodness_of_fit(X, Y, method="ksddual", number_bandwidths=nb, **dual_kw)
    return setting, method, rep, int(r.reject), time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results_v2.csv"))
    ap.add_argument("--families", default="two,ind,gof")
    a = ap.parse_args()
    cells = [(s, m) for f in a.families.split(",") for s in FAMILIES[f][0] for m in FAMILIES[f][1]]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as fh:
            done = {(r["setting"], r["method"], int(r["rep"])) for r in csv.DictReader(fh)}
    jobs = [(s, m, r) for r in range(a.reps) for (s, m) in cells if (s, m, r) not in done]
    print(len(jobs), "jobs", flush=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as fh, Pool(a.procs) as pool:
        w = csv.writer(fh)
        if new: w.writerow(["setting", "method", "rep", "reject", "seconds"])
        for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2)):
            w.writerow(row); fh.flush()
            if i % 100 == 0: print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
