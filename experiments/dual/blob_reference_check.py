"""Usage: DUAL_REF=/path/to/MMD-HSIC-DUAL python experiments/dual/blob_reference_check.py N R   (log: blob_reference_check.log)
"""
"""Diagnostic: the authors' released MMD-DUAL package (MIT) on Blob-D, Gaussian kernel at the median ('Agg', 1 bandwidth),
their default training (1000 epochs, lr 5e-4, batch 100), wild bootstrap 500. Compare with kt on the same data."""
import sys, os, importlib.util, contextlib, io
import numpy as np
REF = os.environ.get("DUAL_REF", "/home/user/yeager20001118/mmd-hsic-dual"); sys.path.insert(0, REF)
if not hasattr(np, "float_"): np.float_ = np.float64
import torch
from MMD_DUAL.MMD_DUAL import train_MMD_DUAL, TST_MMD_DUAL
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
import kt.dual as kd
spec = importlib.util.spec_from_file_location("bb", os.path.join(os.path.dirname(os.path.abspath(__file__)), "blob_benchmark.py")); bb = importlib.util.module_from_spec(spec); spec.loader.exec_module(bb)
N, R = int(sys.argv[1]), int(sys.argv[2])
ref_rej = kt_rej = 0
for r in range(R):
    rng = np.random.default_rng(np.random.SeedSequence([4242, N, r]))
    Xtr, Ytr, Xte, Yte = bb.sample_p(N, rng), bb.sample_q(N, rng), bb.sample_p(N, rng), bb.sample_q(N, rng)
    with contextlib.redirect_stdout(io.StringIO()):
        model = train_MMD_DUAL(torch.tensor(Xtr), torch.tensor(Ytr), rs=r, N_epoch=1000, n_bandwidth=[1, 0], way=["Agg", "Fuse"])
        ref_rej += bool(TST_MMD_DUAL(torch.tensor(Xte), torch.tensor(Yte), rs=r, n_per=500, model_DUAL=model))
    bw_ref = [float(p.detach()) for p in model.bandwidths]
    m = kd.fit_mmddual(Xtr, Ytr, kernels="gaussian", number_bandwidths=1, init="agg", learn=True, epochs=1000, learning_rate=5e-4, seed=r)
    kt_rej += kd.test_mmddual(m, Xte, Yte, n_bootstrap=500, seed=r)
    if r < 3: print(f"  rep {r}: reference learned bandwidth {bw_ref}, kt learned {m.bandwidths.round(3).tolist()}", flush=True)
print(f"N={N}, R={R}: reference package power {ref_rej / R:.3f}; kt power {kt_rej / R:.3f}")
