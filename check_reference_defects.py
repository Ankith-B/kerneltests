"""Demonstrate the five reference defects on the pinned reference commits (see experiments/parity/REFERENCES.md).

(i) mmdagg p-values and (ii) ksdagg assertion are demonstrated by check_bug_and_level.py and check_ksdagg_vs_reference.py;
this script demonstrates (iii) missing import, (iv) HSIC bandwidth check, (v) automatic batch size (measured peak memory),
and shows that kt behaves correctly in each case.  Needs REF_AGGINC.
"""
import os, sys, subprocess, importlib.util, warnings
import numpy as np

REF = os.environ.get("REF_AGGINC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "refs", "agginc"))
spec = importlib.util.spec_from_file_location("refagg", os.path.join(REF, "agginc/np.py"))
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
from kt.agginc import agginc
rng = np.random.default_rng(0)
X, Y = rng.standard_normal((60, 3)), rng.standard_normal((60, 2))
print("reference commit:", subprocess.run(["git", "-C", REF, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip())

print("\n(iii) non-default number_bandwidths for hsic")
try:
    ref.agginc("hsic", X, Y, number_bandwidths=5, B1=50, B2=50, B3=10)
    print("  reference: no error")
except Exception as e:
    print(f"  reference raises {type(e).__name__}: {e}")
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    out = agginc("hsic", X, Y, number_bandwidths=5, B1=50, B2=50, B3=10)
print(f"  kt: returns {out} and emits {len(w)} warning(s)")

print("\n(iv) HSIC bandwidths with an empty second list")
try:
    ref.agginc("hsic", X, Y, bandwidths=[[1.0, 2.0], []], B1=50, B2=50, B3=10)
    print("  reference: accepted (no AssertionError from the input check)")
except AssertionError as e:
    print("  reference: AssertionError (check works)")
except Exception as e:
    print(f"  reference: input check passed, then failed later with {type(e).__name__}: {e}")
try:
    agginc("hsic", X, Y, bandwidths=[[1.0, 2.0], []], B1=50, B2=50, B3=10)
except ValueError as e:
    print(f"  kt: ValueError: {e}")

print("\n(v) batch_size='auto': peak memory, reference vs kt (same data, n=1000, d=10, B1=B2=250, R=200)")
child = r'''
import os, sys, resource, importlib.util, numpy as np
which = sys.argv[1]
rng = np.random.default_rng(1); X = rng.standard_normal((1000, 10)); Y = rng.standard_normal((1000, 10)) + 0.05
if which == "ref":
    spec = importlib.util.spec_from_file_location("refagg", os.path.join(os.environ["REF_AGGINC"], "agginc/np.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); f = m.agginc
else:
    from kt.agginc import agginc as f
out = f("mmd", X, Y, R=200, B1=250, B2=250, B3=20, batch_size="auto")
print(int(out), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
'''
res = {}
for which in ("ref", "kt"):
    r = subprocess.run([sys.executable, "-c", child, which], capture_output=True, text=True, env={**os.environ, "REF_AGGINC": REF})
    out, mb = r.stdout.split() if r.stdout.strip() else ("error", "nan")
    res[which] = (out, float(mb) if mb != "nan" else float("nan"))
    print(f"  {which}: decision {out}, peak RSS {res[which][1]:.0f} MB" + (f"  [stderr: {r.stderr.strip()[-200:]}]" if r.returncode else ""))
import psutil
nbw = 10
bs_ref = int(psutil.virtual_memory().total * 0.8 / (8 * nbw))
print(f"  reference batch size on this machine = {bs_ref:,} columns, far above B = 500, i.e. a single batch of (len(ii) x 500) floats")
print(f"  peak memory ratio reference/kt = {res['ref'][1] / res['kt'][1]:.1f}x; decisions equal: {res['ref'][0] == res['kt'][0]}")
