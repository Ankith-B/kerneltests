"""Type I error at n = 500 with B1 = B2 = 500 (the earlier n = 500 level run used B = 100, which is conservative).

Reuses the data generation, seeds and job planner of run.py, restricted to the null settings at n = 500 and the first
--reps repetitions (default 400; chunks of 50). Resumable. Usage: python experiments/level_power/run_level_n500_B500.py [--procs 4]
"""
import os, sys, csv, importlib.util, multiprocessing as mp, argparse
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("lp", os.path.join(HERE, "run.py"))
lp = importlib.util.module_from_spec(spec); sys.modules["lp"] = lp; spec.loader.exec_module(lp)   # registered so pool workers can unpickle lp.chunk2

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=4); ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--out", default=os.path.join(HERE, "results_level_n500_B500.csv")); a = ap.parse_args()
    jobs = [j for j in lp.plan(False, 500) if j[2] == 0.0 and j[3] == 500 and j[5] < a.reps]
    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            done = {(r["study"], r["method"], int(r["d"]), int(r["rep"])) for r in csv.DictReader(f)}
    todo = [j for j in jobs if not all((j[0], j[1], j[4], r) in done for r in range(j[5], j[5] + j[6]))]
    print(len(todo), "chunks of 50 repetitions", flush=True)
    new = not os.path.exists(a.out)
    with open(a.out, "a", newline="") as f, mp.Pool(a.procs) as pool:
        w = csv.writer(f)
        if new: w.writerow(["study", "method", "effect", "n", "d", "rep", "data_seed", "reject", "seconds"])
        for i, rows in enumerate(pool.imap_unordered(lp.chunk2, todo)):
            w.writerows(rows); f.flush(); print(f"{i + 1}/{len(todo)}", flush=True)
