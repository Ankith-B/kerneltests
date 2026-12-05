"""Goodness of fit with a samplable model: does DUAL work once it is calibrated correctly?

Model N(0, I_d), score -x; n = 300. KSD-DUAL splits the rows 50/50. Methods:
  dual_wild_c10_abs     wild bootstrap, Sigma from the observed sample, 10 bandwidths, ridge 1e-8 (the configuration
                        that rejected a true null 67.5% of the time in study v2)
  dual_param_c10_abs    the same kernels and ridge, but Sigma from a null sample and parametric calibration (exact level)
  dual_param_c4_rel     4 bandwidths, relative ridge 1e-3, parametric (the recommended configuration)
  dual_param_c4_rel_L   the same with learned bandwidths
  ksdagg_param_all/half KSDAgg with parametric calibration (exact; bandwidth grid from an independent null sample),
                        on all rows / on the test half only
Usage: python experiments/ksddual/run_param.py [--reps 150] [--procs 4]; resumable; writes results_param.csv
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(v, "1")
import argparse, csv, time, warnings, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
N, B = 300, 300
SETTINGS = ["null_d2", "null_d5", "shift_d5", "scale_d5", "t5_d5"]
METHODS = ["dual_wild_c10_abs", "dual_param_c10_abs", "dual_param_c4_rel", "dual_param_c4_rel_L", "ksdagg_param_all", "ksdagg_param_half"]


def make(setting, rng):
    d = 2 if setting.endswith("d2") else 5
    Z = rng.standard_normal((N, d))
    if setting.startswith("null"): return Z
    if setting == "shift_d5": return Z + 0.2
    if setting == "scale_d5": return 1.25 * Z
    return rng.standard_t(5, size=(N, d)) * np.sqrt(3 / 5)


def sampler_for(d):
    def f(n, rng):
        Z = rng.standard_normal((n, d)); return Z, -Z
    return f


def ksdagg_param(X, seed, nb=10):
    import kt
    from kt import ksddual as kk, dual as kd
    n, d = X.shape; rs = np.random.RandomState(seed)
    bws = kk._default_bandwidths(rs.standard_normal((n, d)), nb)        # data-independent grid
    def sims():
        out = np.empty((nb, B))
        for b in range(B):
            Z = rs.standard_normal((n, d)); out[:, b] = kd._U(np, kk._stein_stack(np, kk._stein_parts(Z, -Z), bws, d))
        return out
    return kt.goodness_of_fit(X, -X, method="ksdagg", approx_type="parametric", B1=sims(), B2=sims(), bandwidths=bws)


def run(job):
    import kt
    warnings.filterwarnings("ignore")
    s, m, rep = job
    rng = np.random.default_rng(np.random.SeedSequence([20260505, SETTINGS.index(s), rep]))
    X = make(s, rng); d = X.shape[1]; seed = 7000 + rep
    t = time.perf_counter()
    if m == "ksdagg_param_all": r = ksdagg_param(X, seed)
    elif m == "ksdagg_param_half": r = ksdagg_param(X[N // 2:], seed)
    else:
        kw = dict(method="ksddual", n_bootstrap=B, seed=seed)
        if m == "dual_wild_c10_abs": kw.update(number_bandwidths=10, reg=1e-8, relative_reg=False, learn=False)
        elif m == "dual_param_c10_abs": kw.update(number_bandwidths=10, reg=1e-8, relative_reg=False, learn=False, sampler=sampler_for(d))
        elif m == "dual_param_c4_rel": kw.update(learn=False, sampler=sampler_for(d))
        elif m == "dual_param_c4_rel_L": kw.update(learn=True, sampler=sampler_for(d))
        r = kt.goodness_of_fit(X, -X, **kw)
    return s, m, rep, int(r.reject), time.perf_counter() - t


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=150); ap.add_argument("--procs", type=int, default=4); a = ap.parse_args()
    out = os.path.join(HERE, "results_param.csv"); done = set()
    if os.path.exists(out):
        with open(out) as f: done = {(r["setting"], r["method"], int(r["rep"])) for r in csv.DictReader(f)}
    jobs = [(s, m, r) for r in range(a.reps) for s in SETTINGS for m in METHODS if (s, m, r) not in done]
    print(len(jobs), "jobs", flush=True); new = not os.path.exists(out)
    with open(out, "a", newline="") as f, mp.Pool(a.procs) as pool:
        w = csv.writer(f)
        if new: w.writerow(["setting", "method", "rep", "reject", "seconds"])
        for i, row in enumerate(pool.imap_unordered(run, jobs, chunksize=2)):
            w.writerow(row); f.flush()
            if i % 100 == 0: print(f"{i}/{len(jobs)}", flush=True)
