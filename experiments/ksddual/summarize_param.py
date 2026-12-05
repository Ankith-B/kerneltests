"""Summarise results_param.csv: rates with Clopper-Pearson intervals and paired exact McNemar tests (same data per repetition)."""
import csv, os, collections
import numpy as np
from scipy.stats import beta, binom
HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS = ["null_d2", "null_d5", "shift_d5", "scale_d5", "t5_d5"]
METHODS = ["dual_wild_c10_abs", "dual_param_c10_abs", "dual_param_c4_rel", "dual_param_c4_rel_L", "ksdagg_param_all", "ksdagg_param_half"]
PAIRS = [("dual_param_c10_abs", "dual_wild_c10_abs"), ("dual_param_c4_rel", "ksdagg_param_half"),
         ("dual_param_c4_rel_L", "ksdagg_param_half"), ("dual_param_c4_rel_L", "dual_param_c4_rel"),
         ("dual_param_c4_rel", "ksdagg_param_all"), ("ksdagg_param_all", "ksdagg_param_half")]
cells = collections.defaultdict(dict)
with open(os.path.join(HERE, "results_param.csv")) as f:
    for r in csv.DictReader(f):
        cells[(r["setting"], r["method"])][int(r["rep"])] = (int(r["reject"]), float(r["seconds"]))
reps = sorted(set.intersection(*[set(cells[(s, m)]) for s in SETTINGS for m in METHODS]))
R = len(reps)
cp = lambda k, n: (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1), 1.0 if k == n else beta.ppf(.975, k + 1, n - k))
mc = lambda b, c: 1.0 if b + c == 0 else min(1.0, 2 * binom.cdf(min(b, c), b + c, .5))
out = [f"# Goodness of fit with a samplable model (generated): R = {R} complete repetitions\n",
       "| setting | " + " | ".join(METHODS) + " |\n|---|" + "---|" * len(METHODS)]
for s in SETTINGS:
    row = []
    for m in METHODS:
        k = sum(cells[(s, m)][r][0] for r in reps); lo, hi = cp(k, R); row.append(f"{k / R:.3f} [{lo:.2f},{hi:.2f}]")
    out.append(f"| {s} | " + " | ".join(row) + " |")
out.append("\nMean seconds per test: " + ", ".join(f"{m} {np.mean([cells[(s, m)][r][1] for s in SETTINGS for r in reps]):.2f}" for m in METHODS))
out.append("\n## Paired comparisons (b = only A rejects, c = only B rejects; exact McNemar p, uncorrected)\n")
out.append("| setting | A | B | rate A | rate B | b | c | p |\n|---|---|---|---|---|---|---|---|")
for s in SETTINGS:
    for a, b_ in PAIRS:
        ra = np.array([cells[(s, a)][r][0] for r in reps]); rb = np.array([cells[(s, b_)][r][0] for r in reps])
        b = int(np.sum((ra == 1) & (rb == 0))); c = int(np.sum((ra == 0) & (rb == 1)))
        out.append(f"| {s} | {a} | {b_} | {ra.mean():.3f} | {rb.mean():.3f} | {b} | {c} | {mc(b, c):.3f} |")
open(os.path.join(HERE, "results_param.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
