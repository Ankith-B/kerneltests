"""Summarise permutation.csv: rates with Clopper-Pearson intervals, mean seconds, and paired exact McNemar tests
(kt method vs each hyppo permutation test; identical data within a repetition). Only repetitions complete for all methods of a setting."""
import csv, os, collections
import numpy as np
from scipy.stats import beta, binom
HERE = os.path.dirname(os.path.abspath(__file__))
cells = collections.defaultdict(dict)
with open(os.path.join(HERE, "permutation.csv")) as f:
    for r in csv.DictReader(f):
        cells[(r["setting"], r["method"])][int(r["rep"])] = (int(r["reject"]), float(r["seconds"]))
cp = lambda k, n: (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1), 1.0 if k == n else beta.ppf(.975, k + 1, n - k))
mc = lambda b, c: 1.0 if b + c == 0 else min(1.0, 2 * binom.cdf(min(b, c), b + c, .5))
settings = list(dict.fromkeys(s for s, _ in cells))
out = ["# Permutation-calibrated comparison with hyppo (generated)\n"]
for s in settings:
    ms = [m for (ss, m) in cells if ss == s]
    reps = sorted(set.intersection(*[set(cells[(s, m)]) for m in ms]))
    R = len(reps)
    out.append(f"\n## {s}: R = {R}\n\n| method | rate | 95% CI | mean s |\n|---|---|---|---|")
    for m in ms:
        k = sum(cells[(s, m)][r][0] for r in reps); lo, hi = cp(k, R)
        out.append(f"| {m} | {k / R:.3f} | [{lo:.3f}, {hi:.3f}] | {np.mean([cells[(s, m)][r][1] for r in reps]):.2f} |")
    kt_ms = [m for m in ms if m.startswith("kt.")]; hy = [m for m in ms if m.startswith("hyppo.")]
    out.append("\n| paired: kt | hyppo | b (only kt) | c (only hyppo) | p |\n|---|---|---|---|---|")
    for a in kt_ms:
        for b_ in hy:
            ra = np.array([cells[(s, a)][r][0] for r in reps]); rb = np.array([cells[(s, b_)][r][0] for r in reps])
            b = int(np.sum((ra == 1) & (rb == 0))); c = int(np.sum((ra == 0) & (rb == 1)))
            out.append(f"| {a} | {b_} | {b} | {c} | {mc(b, c):.3f} |")
open(os.path.join(HERE, "permutation.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
