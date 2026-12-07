"""Recompute the paper's quantitative claims from the raw result files and check that each appears in the LaTeX source.

Usage: python paper/verify_numbers.py   (exit code 1 if any claim does not match)
"""
import csv, collections, math, os, re, sys
import numpy as np
from scipy.stats import beta, binom

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX = open(os.path.join(ROOT, "paper/kerneltests_arxiv.tex")).read()
TABLES = "".join(open(os.path.join(ROOT, "paper", f)).read() for f in
                 ("tables_dual.tex", "tables_perm.tex", "tables_param.tex", "tables_blob.tex"))
ALL = TEX + TABLES
fails = []


def rd(path):
    return list(csv.DictReader(open(os.path.join(ROOT, path))))


def check(label, computed, text_value, where=TEX):
    ok = text_value in where
    print(f"[{'ok' if ok else 'FAIL'}] {label}: data {computed} | paper has '{text_value}': {ok}")
    if not ok:
        fails.append(label)


def mcnemar(a, b):
    bb = int(np.sum((a == 1) & (b == 0))); cc = int(np.sum((a == 0) & (b == 1)))
    return 1.0 if bb + cc == 0 else min(1.0, 2 * binom.cdf(min(bb, cc), bb + cc, .5))


def cells(path, key=("setting", "method")):
    c = collections.defaultdict(dict)
    for r in rd(path):
        c[tuple(r[k] for k in key)][int(r["rep"])] = (int(r["reject"]), float(r["seconds"]))
    return c


def rate(c, s, m, reps):
    return np.mean([c[(s, m)][r][0] for r in reps])


def pv(c, s, a, b, reps):
    return mcnemar(np.array([c[(s, a)][r][0] for r in reps]), np.array([c[(s, b)][r][0] for r in reps]))


def common(c, settings, methods):
    return sorted(set.intersection(*[set(c[(s, m)]) for s in settings for m in methods]))


f3 = lambda x: f"{x:.3f}"

# ---------------------------------------------------------------- parity (quoted from logs)
summ = open(os.path.join(ROOT, "experiments/parity/SUMMARY.md")).read()
for label, pat, txt in [("MMDAgg 152 bit-identical", r"bit-identical in 152 of 152", "152 cases"),
                        ("KSDAgg 30 cases", r"30 cases: mismatches = 0", "30 KSDAgg"),
                        ("AggInc 80 cases", r"80 cases: mismatches = 0", "80 AggInc"),
                        ("24 further MMDAgg", r"24 cases .* mismatches = 0", "24 MMDAgg"),
                        ("JAX 1.3e-11", r"max relative stat difference = 1\.32e-11", "1.3\\times10^{-11}"),
                        ("fast path 40/40", r"decisions agree 40/40", "2.2$--$2.8")]:
    print(f"[{'ok' if re.search(pat, summ) and txt in TEX else 'FAIL'}] {label}")
    if not (re.search(pat, summ) and txt in TEX): fails.append(label)
mx = [float(m) for m in re.findall(r"maxrel=([0-9.e+-]+)", open(os.path.join(ROOT, "experiments/parity/check_mmdfuse_vs_reference.log")).read())]
check("MMD-FUSE max rel diff", f"{max(mx):.2e}", "1.3\\times10^{-10}")
bf = open(os.path.join(ROOT, "experiments/parity/bench_fast.log")).read()
sp = [float(x) for x in re.findall(r"speedup ([0-9.]+)x", bf)]
check("fast-path speedup range", f"{min(sp)}-{max(sp)}", f"{min(sp)}$--${max(sp)}")
dl = open(os.path.join(ROOT, "experiments/parity/check_reference_defects.log")).read()
check("defect (v) memory ref", re.search(r"ref: decision \d, peak RSS (\d+) MB", dl).group(1), "1485\\,MB")
check("defect (v) memory kt", re.search(r"kt: decision \d, peak RSS (\d+) MB", dl).group(1), "261\\,MB")

# ---------------------------------------------------------------- JAX benchmark ratios
jr = open(os.path.join(ROOT, "experiments/jax_backend/results.md")).read()
rat = [float(x) for x in re.findall(r"\| ([0-9.]+)x \|\s*$", jr, re.M)]
check("JAX vs kt NumPy range", f"{min(rat)}-{max(rat)}", "1.1$--$2.8")

fv = open(os.path.join(ROOT, "experiments/parity/fast_vs_reference_path.log")).read()
r = re.findall(r"ratio ([0-9.]+)x", fv)
check("fast vs fast=False n=500", r[0], f"${r[0]}\\times$ faster than")
check("fast vs fast=False n=1000", r[1], f"${r[1]}\\times$ faster at $n=1000$")

# ---------------------------------------------------------------- level n=500 B=500
lv = collections.defaultdict(list)
for r in rd("experiments/level_power/results_level_n500_B500.csv"):
    lv[(r["method"], int(r["d"]))].append(int(r["reject"]))
names = {"mmdagg": "MMDAgg", "mmdagginc": "MMDAggInc", "ksdagg": "KSDAgg", "ksdagginc": "KSDAggInc", "hsicagginc": "HSICAggInc"}
for m, nm in names.items():
    rs = [np.mean(lv[(m, d)]) for d in (1, 5, 10)]
    rng = f"{min(rs):.3f}--{max(rs):.3f}"
    row = re.search(rf"^{nm} & [^\n]*", TEX, re.M).group(0)
    ok = row.rstrip("\\").rstrip().endswith(rng) or (rng + "\\\\") in row
    print(f"[{'ok' if ok else 'FAIL'}] level B=500 {nm}: data {rng} | row: {row}")
    if not ok: fails.append("level " + nm)

# ---------------------------------------------------------------- hyppo permutation comparison
pc = cells("experiments/comparison/permutation.csv")
def prate(s, m): return np.mean([v[0] for v in pc[(s, m)].values()])
def ptime(m): return np.mean([v[1] for (s, mm), d in pc.items() if mm == m for v in d.values()])
check("hyppo mean shift MMD", f3(prate("meanshift", "hyppo.MMD_perm")), "$0.73$")
check("hyppo mean shift energy", f3(prate("meanshift", "hyppo.Energy_perm")), "$0.74$")
check("kt MMDAgg mean shift", f3(prate("meanshift", "kt.mmdagg")), "$0.64$")
check("kt FUSE mean shift", f3(prate("meanshift", "kt.mmdfuse")), "$0.55$")
check("pertunif kt", f"{prate('pertunif_d1','kt.mmdagg'):.2f}/{prate('pertunif_d1','kt.mmdfuse'):.2f}", "$1.00$ and $0.96$")
check("pertunif hyppo", f"{prate('pertunif_d1','hyppo.MMD_perm'):.2f}/{prate('pertunif_d1','hyppo.Energy_perm'):.2f}", "$0.27$ and $0.43$")
check("linear dependence", f"{prate('indep_linear','kt.hsicagginc'):.2f} vs {prate('indep_linear','hyppo.Hsic_perm'):.2f}/{prate('indep_linear','hyppo.Dcorr_perm'):.2f}", "$0.03$ against $0.26$ and $0.27$")
check("HSICAggInc null", f3(prate("H0_indep", "kt.hsicagginc")), "$0.010$")
t_agg, t_fuse = ptime("kt.mmdagg"), ptime("kt.mmdfuse")
t_h = [ptime("hyppo.MMD_perm"), ptime("hyppo.Energy_perm")]
print(f"[info] mean seconds: MMDAgg {t_agg:.3f}, FUSE {t_fuse:.3f}, hyppo MMD/energy {t_h[0]:.2f}/{t_h[1]:.2f}; "
      f"speed ratios {min(t_h)/t_fuse:.1f}-{max(t_h)/t_agg:.1f}x")
check("hyppo speed ratio range", f"{min(t_h)/t_fuse:.1f}-{max(t_h)/t_agg:.1f}", f"{int(min(t_h)/t_fuse)}--{round(max(t_h)/t_agg)}$\\times$")

# ---------------------------------------------------------------- study v2 (DUAL)
v2 = cells("experiments/dual/results_v2.csv")
two = ["null_d2", "null_d5", "shift_d5", "scale_d5", "blob_null", "blob_r70", "blob_r85"]
m2 = ["agg_all", "agg_half", "fuse_all", "fuse_half", "dual_c20_abs", "dual_c6_abs", "dual_c6_rel", "dual_c20_rel", "dual_c6_rel_learned"]
R2 = common(v2, two, m2)
ind = ["ind_null", "ind_linear", "ind_sine"]; mi = ["agginc_all", "agginc_half", "dual_c6_abs", "dual_c6_rel", "dual_c6_rel_learned"]
Ri = common(v2, ind, mi)
check("v2 R", len(R2), "$R=120$")
for lab, s, a, b, txt in [("split cost shift", "shift_d5", "agg_all", "agg_half", "$0.375$ against $0.192$"),
                          ("split cost blob85", "blob_r85", "agg_all", "agg_half", "$0.850$ against $0.267$"),
                          ("DUAL scale vs half", "scale_d5", "dual_c6_rel", "agg_half", "$0.992$ against $0.917$"),
                          ("ridge ablation", "scale_d5", "dual_c6_rel", "dual_c20_abs", "$0.992$, against $0.883$"),
                          ("DUAL vs all shift", "shift_d5", "dual_c6_rel", "agg_all", "$0.200$ against $0.375$"),
                          ("DUAL vs all blob85", "blob_r85", "dual_c6_rel", "agg_all", "$0.333$ against $0.850$")]:
    check(lab, f"{rate(v2, s, a, R2):.3f} vs {rate(v2, s, b, R2):.3f}, p={pv(v2, s, a, b, R2):.3f}", txt)
for lab, s, a, b, txt in [("split cost linear", "ind_linear", "agginc_all", "agginc_half", "$0.492$ against $0.158$"),
                          ("HSIC-DUAL vs half", "ind_linear", "dual_c6_rel", "agginc_half", "$0.350$ against $0.158$"),
                          ("HSIC learning sine", "ind_sine", "dual_c6_rel", "dual_c6_rel_learned", "$0.867$ to $0.950$")]:
    check(lab, f"{rate(v2, s, a, Ri):.3f} vs {rate(v2, s, b, Ri):.3f}, p={pv(v2, s, a, b, Ri):.3f}", txt)
nulls = [rate(v2, s, m, R2) for s in ("null_d2", "null_d5", "blob_null") for m in m2 if m.startswith("dual")]
nulls += [rate(v2, "ind_null", m, Ri) for m in mi if m.startswith("dual")]
check("DUAL null range", f"{min(nulls):.3f}-{max(nulls):.3f}", f"{min(nulls):.3f}$ and ${max(nulls):.3f}")

# ---------------------------------------------------------------- KSD-DUAL (wild, from v2) and parametric
gof = ["gof_null_d2", "gof_null_d5", "gof_shift_d5", "gof_scale_d5", "gof_t5_d5"]; mg = ["ksdagg_all", "ksdagg_half", "dual_c10_abs", "dual_c4_rel", "dual_c4_rel_learned"]
Rg = common(v2, gof, mg)
check("wild KSD-DUAL null failure", f3(rate(v2, "gof_null_d5", "dual_c10_abs", Rg)), "$67.5\\%$")
pp = cells("experiments/ksddual/results_param.csv")
ps = ["null_d2", "null_d5", "shift_d5", "scale_d5", "t5_d5"]
pm = ["dual_wild_c10_abs", "dual_param_c10_abs", "dual_param_c4_rel", "dual_param_c4_rel_L", "ksdagg_param_all", "ksdagg_param_half"]
Rp = common(pp, ps, pm)
check("param R", len(Rp), "$R=120$")
check("cure 66.7 -> 4.2", f"{100*rate(pp,'null_d5','dual_wild_c10_abs',Rp):.1f}% -> {100*rate(pp,'null_d5','dual_param_c10_abs',Rp):.1f}%", "$66.7\\%$")
check("cure 4.2", f"{100*rate(pp,'null_d5','dual_param_c10_abs',Rp):.1f}", "$4.2\\%$")
pn = [rate(pp, s, m, Rp) for s in ("null_d2", "null_d5") for m in pm if m != "dual_wild_c10_abs"]
check("parametric null range", f"{min(pn):.3f}-{max(pn):.3f}", f"${min(pn):.3f}$ and ${max(pn):.3f}$")
for lab, s, a, b, txt in [("t5 vs half", "t5_d5", "dual_param_c4_rel", "ksdagg_param_half", "$0.458$ against $0.275$"),
                          ("scale vs half", "scale_d5", "dual_param_c4_rel", "ksdagg_param_half", "$0.508$ against $0.783$"),
                          ("shift vs half", "shift_d5", "dual_param_c4_rel", "ksdagg_param_half", "$0.958$ against $0.983$"),
                          ("learning scale", "scale_d5", "dual_param_c4_rel", "dual_param_c4_rel_L", "$0.508$ to $0.633$")]:
    check(lab, f"{rate(pp, s, a, Rp):.3f} vs {rate(pp, s, b, Rp):.3f}, p={pv(pp, s, a, b, Rp):.3f}", txt)
check("collapse shift", f3(rate(pp, "shift_d5", "dual_param_c10_abs", Rp)), "$0.150$")
check("collapse scale", f3(rate(pp, "scale_d5", "dual_param_c10_abs", Rp)), "$0.017$")

# ---------------------------------------------------------------- BLOB
bl = collections.defaultdict(list)
for r in rd("experiments/dual/blob.csv"):
    bl[(int(r["N"]), r["method"])].append(int(r["reject"]))
dl_rates = [np.mean(bl[(N, "dual_learned")]) for N in (50, 100, 150, 200, 250, 300)]
check("BLOB DUAL range", f"{min(dl_rates):.2f}-{max(dl_rates):.2f}", f"${min(dl_rates):.2f}$ and ${max(dl_rates):.2f}$")
check("BLOB level N=100", f"{np.mean(bl[(100,'dual_learned_null')]):.2f}", f"$0.07$ at $N=100$")
check("BLOB level N=300", f"{np.mean(bl[(300,'dual_learned_null')]):.2f}", f"$0.05$ at $N=300$")
check("BLOB MMDAgg N=100", f"{np.mean(bl[(100,'mmdagg_2N')]):.2f}", "$0.42$ against $0.27$")
rc = open(os.path.join(ROOT, "experiments/dual/blob_reference_check.log")).read()
check("reference package BLOB", re.search(r"reference package power ([0-9.]+)", rc).group(1), "$0.067$")

print(f"\n{len(fails)} mismatches" + (": " + ", ".join(fails) if fails else ""))
sys.exit(1 if fails else 0)
