"""Summarise blob.csv next to the DUAL paper's Table 2 (heuristic initialisation). Writes blob.md."""
import csv, os, collections, importlib.util
import numpy as np
from scipy.stats import beta
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bb", os.path.join(HERE, "blob_benchmark.py")); bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
cells = collections.defaultdict(list)
with open(os.path.join(HERE, "blob.csv")) as f:
    for r in csv.DictReader(f):
        cells[(int(r["N"]), r["method"])].append(int(r["reject"]))
cp = lambda k, n: (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1), 1.0 if k == n else beta.ppf(.975, k + 1, n - k))
out = ["# BLOB benchmark: kt vs the DUAL paper's Table 2 (generated)\n",
       "kt: rejection rate [95% Clopper-Pearson] over R repetitions; paper: mean over 10 seeds x 100 tests.\n",
       "| N | method | R | kt | 95% CI | paper | paper inside CI |\n|---|---|---|---|---|---|---|"]
names = {"dual_learned": "MMD-DUAL (learned)", "dual_fixed": "MMD-DUAL (fixed kernels)", "mmdagg_2N": "MMDAgg (2N)", "mmdfuse_2N": "MMD-FUSE (2N)"}
for i, N in enumerate(bb.NS):
    for m in ("dual_learned", "dual_fixed", "mmdagg_2N", "mmdfuse_2N"):
        v = cells.get((N, m), [])
        if not v: continue
        k, R = sum(v), len(v); lo, hi = cp(k, R)
        pap = bb.PAPER.get(m, [None] * 6)[i]
        inside = "" if pap is None else ("yes" if lo <= pap <= hi else "no")
        out.append(f"| {N} | {names[m]} | {R} | {k / R:.3f} | [{lo:.3f}, {hi:.3f}] | {'' if pap is None else f'{pap:.3f}'} | {inside} |")
out.append("\n## Level (both samples from P)\n\n| N | R | rate | 95% CI |\n|---|---|---|---|")
for N in (100, 300):
    v = cells.get((N, "dual_learned_null"), [])
    if v:
        lo, hi = cp(sum(v), len(v)); out.append(f"| {N} | {len(v)} | {sum(v) / len(v):.3f} | [{lo:.3f}, {hi:.3f}] |")
open(os.path.join(HERE, "blob.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
