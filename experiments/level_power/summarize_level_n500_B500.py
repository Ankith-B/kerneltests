import csv, os, collections
from scipy.stats import beta
HERE = os.path.dirname(os.path.abspath(__file__))
cells = collections.defaultdict(list)
for r in csv.DictReader(open(os.path.join(HERE, "results_level_n500_B500.csv"))):
    cells[(r["method"], int(r["d"]))].append(int(r["reject"]))
cp = lambda k, n: (0.0 if k == 0 else beta.ppf(.025, k, n - k + 1), 1.0 if k == n else beta.ppf(.975, k + 1, n - k))
out = ["# Level at n=500 with B1=B2=500 (generated)\n", "| method | d | R | rate | 95% CP CI |\n|---|---|---|---|---|"]
for (m, d), v in sorted(cells.items()):
    lo, hi = cp(sum(v), len(v)); out.append(f"| {m} | {d} | {len(v)} | {sum(v) / len(v):.3f} | [{lo:.3f}, {hi:.3f}] |")
open(os.path.join(HERE, "results_level_n500_B500.md"), "w").write("\n".join(out) + "\n"); print("\n".join(out))
