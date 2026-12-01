"""Level/power of the EXPERIMENTAL KSD-DUAL against KSDAgg. Model: N(0, I_d), score(x) = -x.

DUAL-style protocol: KSD-DUAL splits the rows 50/50 (train/test); KSDAgg gets all rows.
Usage: python experiments/ksddual/run.py [--reps 300] [--procs 4]   (resumable; then python summarize.py there)
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import argparse, csv, time
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
N, B = 300, 300
SETTINGS = ["null_d2", "null_d5", "shift_d5", "scale_d5", "t5_d5"]
METHODS = ["ksdagg", "ksddual_fixed", "ksddual_learned"]


def make(setting, rng):
    d = 2 if setting.endswith("d2") else 5
    Z = rng.standard_normal((N, d))
    if setting.startswith("null"):  return Z
    if setting == "shift_d5":       return Z + 0.2
    if setting == "scale_d5":       return 1.25 * Z
    if setting == "t5_d5":          return rng.standard_t(5, size=(N, d)) * np.sqrt(3 / 5)   # unit variance
    raise KeyError(setting)


def run_one(job):
    import kt
    setting, method, rep = job
    rng = np.random.default_rng(np.random.SeedSequence([20260202, SETTINGS.index(setting), rep]))
    X = make(setting, rng)
    t = time.perf_counter()
    kw = dict(seed=2000 + rep)
    if method == "ksdagg":
        r = kt.goodness_of_fit(X, -X, method="ksdagg", B1=B, B2=B, **kw)
    elif method == "ksddual_fixed":
        r = kt.goodness_of_fit(X, -X, method="ksddual", learn=False, n_bootstrap=B, **kw)
    else:
        r = kt.goodness_of_fit(X, -X, method="ksddual", learn=True, n_bootstrap=B, **kw)
    return setting, method, rep, int(r.reject), time.perf_counter() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=300); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(HERE, "results.csv"))
    a = ap.parse_args()
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(r["setting"], r["method"], int(r["rep"])) for r in csv.DictReader(f)}
    jobs = [(s, m, r) for r in range(a.reps) for s in SETTINGS for m in METHODS if (s, m, r) not in done]
    print(len(jobs), "jobs", flush=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, Pool(a.procs) as pool:
        w = csv.writer(f)
        if new: w.writerow(["setting", "method", "rep", "reject", "seconds"])
        for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=4)):
            w.writerow(row)
            if i % 100 == 0: f.flush(); print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
