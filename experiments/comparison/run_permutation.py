"""Like-for-like comparison with hyppo using *permutation* calibration (auto=False, 500 resamples), n = 200.

The earlier comparison used hyppo's default chi-square approximation, which is a different algorithm. Here hyppo's MMD, Energy,
Hsic and Dcorr use 500 permutations, kt's tests use 500 resamples. Same data as run_comparison.py (settings and generators reused).
Usage: python experiments/comparison/run_permutation.py [--reps 200] [--procs 4]; resumable; writes permutation.csv
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import sys, csv, time, argparse, warnings, importlib.util, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
warnings.filterwarnings("ignore")
spec = importlib.util.spec_from_file_location("rc", os.path.join(HERE, "run_comparison.py"))
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
N, B = 200, 500
SETTINGS = {"H0_two": 2, "meanshift": 2, "mixture_fine": 2, "pertunif_d1": 2, "H0_indep": 1, "indep_sin": 1, "indep_linear": 1}
METHODS = {2: ["kt.mmdagg", "kt.mmdfuse", "hyppo.MMD_perm", "hyppo.Energy_perm"], 1: ["kt.hsicagginc", "hyppo.Hsic_perm", "hyppo.Dcorr_perm"]}


def run(job):
    import kt
    from hyppo.ksample import MMD, Energy
    from hyppo.independence import Hsic, Dcorr
    s, m, rep = job
    rng = np.random.default_rng(np.random.SeedSequence([20260404, list(SETTINGS).index(s), rep]))
    X, Y = rc.gen(s, N, rng)
    t = time.perf_counter()
    if m == "kt.mmdagg": rej = kt.two_sample(X, Y, method="mmdagg", B1=B, B2=B, seed=rep).reject
    elif m == "kt.mmdfuse": rej = kt.two_sample(X, Y, method="mmdfuse", number_permutations=B, seed=rep).reject
    elif m == "kt.hsicagginc": rej = kt.independence(X, Y, method="hsicagginc", seed=rep).reject
    else:
        cls = {"hyppo.MMD_perm": MMD, "hyppo.Energy_perm": Energy, "hyppo.Hsic_perm": Hsic, "hyppo.Dcorr_perm": Dcorr}[m]
        rej = cls().test(X, Y, reps=B, auto=False, workers=1, random_state=rep)[1] < 0.05
    return s, m, rep, int(bool(rej)), time.perf_counter() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=200); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    out = os.path.join(HERE, "permutation.csv"); done = set()
    if os.path.exists(out):
        with open(out) as f: done = {(r["setting"], r["method"], int(r["rep"])) for r in csv.DictReader(f)}
    jobs = [(s, m, r) for r in range(a.reps) for s, k in SETTINGS.items() for m in METHODS[k] if (s, m, r) not in done]
    print(len(jobs), "jobs", flush=True); new = not os.path.exists(out)
    with open(out, "a", newline="") as f, mp.Pool(a.procs) as pool:
        w = csv.writer(f)
        if new: w.writerow(["setting", "method", "rep", "reject", "seconds"])
        for i, row in enumerate(pool.imap_unordered(run, jobs, chunksize=2)):
            w.writerow(row); f.flush()
            if i % 200 == 0: print(f"{i}/{len(jobs)}", flush=True)
