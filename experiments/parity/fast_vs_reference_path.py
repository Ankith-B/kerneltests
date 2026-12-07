"""fast=True vs fast=False (which follows the reference arithmetic) for MMDAgg: speed, decisions, p-values and statistics.
Usage: PYTHONPATH=. python experiments/parity/fast_vs_reference_path.py > experiments/parity/fast_vs_reference_path.log"""
import os, time, statistics as st, platform
import numpy as np
from kt.mmdagg import mmdagg
print("cpus:", os.cpu_count(), "|", platform.processor() or platform.machine())
rng = np.random.default_rng(0)
for n in (500, 1000):
    X = rng.standard_normal((n, 10)); Y = rng.standard_normal((n, 10)) + 0.05
    kw = dict(B1=500, B2=500, B3=50, kernel="laplace_gaussian", seed=1)
    mmdagg(X[:100], Y[:100], **kw)  # warm-up
    res = {}
    for fast in (False, True):
        ts = []
        for _ in range(3):
            t = time.perf_counter(); o = mmdagg(X, Y, fast=fast, return_details=True, **kw); ts.append(time.perf_counter() - t)
        res[fast] = (st.median(ts), o)
    a, b = res[False][1][1], res[True][1][1]
    print(f"n={n}: fast=False {res[False][0]:.2f}s, fast=True {res[True][0]:.2f}s, ratio {res[False][0]/res[True][0]:.2f}x; "
          f"same decision {res[False][1][0] == res[True][1][0]}; max rel stat diff {np.max(np.abs(a['mmd']-b['mmd'])/np.abs(a['mmd'])):.1e}; "
          f"max |p diff| {np.max(np.abs(a['p_value']-b['p_value'])):.1e}")
