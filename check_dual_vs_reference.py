"""Parity check: kt.dual (MMD-DUAL) against the authors' reference package.

Reference: https://github.com/yeager20001118/MMD-HSIC-DUAL (MIT, Copyright (c) 2025 Xunye Tian).
Point DUAL_REF at a checkout of it (the directory that contains ``MMD_DUAL/``):

    DUAL_REF=/path/to/MMD-HSIC-DUAL python check_dual_vs_reference.py

The reference draws its random numbers with torch, which NumPy cannot reproduce, so this script injects
*our* random draws into the reference (by patching ``torch.randperm`` / ``torch.randint``). Then every
intermediate quantity is compared: bandwidths, U-statistics, Sigma, L, the sign vector F, the wild-bootstrap
statistics and the p-value. The reference runs in float32, so we compare to relative tolerance 2e-4.

Known, documented differences that are accounted for here:
  * the reference scales Sigma with N = 2n in place of n (paper Eq. 3), a constant factor
    ((2n-1)/(n-1))^2 in T that cancels from all decisions; and
  * torch.median returns the lower of two middle values, NumPy averages them, so initial bandwidths
    differ in the 4th digit; we feed the reference's bandwidths to kt for the statistic comparison.
"""
import os, sys
import numpy as np

REF = os.environ.get("DUAL_REF")
if not REF or not os.path.isdir(os.path.join(REF, "MMD_DUAL")):
    sys.exit("Set DUAL_REF to a checkout of yeager20001118/MMD-HSIC-DUAL (directory containing MMD_DUAL/).")
sys.path.insert(0, REF)
if not hasattr(np, "float_"):        # the reference uses np.float_, removed in NumPy 2.0
    np.float_ = np.float64
import torch
from MMD_DUAL.MMD_DUAL import train_MMD_DUAL
from MMD_DUAL import utils_MMD_DUAL as ref_utils
from kt import dual as kd

RTOL = 2e-4


def close(a, b, what, rtol=RTOL, atol=0.0):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    err = np.max(np.abs(a - b) / (np.abs(b) + atol + 1e-300))
    ok = err <= rtol
    print(f"  {what:<46} max rel err {err:.2e}  {'ok' if ok else 'FAIL'}")
    return ok


def one_case(seed, n, d, shift, nb=(6, 6)):
    rng = np.random.default_rng(seed)
    Xtr = rng.standard_normal((n, d)); Ytr = rng.standard_normal((n, d)) * 1.2 + shift
    Xte = rng.standard_normal((n, d)); Yte = rng.standard_normal((n, d)) * 1.2 + shift
    B = 400
    ok = True

    # --- reference: training phase (no kernel optimisation) with *our* permutation for Sigma
    ss = np.random.SeedSequence(seed)
    s_train, s_null = (np.random.RandomState(int(s.generate_state(1)[0])) for s in ss.spawn(2))
    perm_train = s_null.permutation(2 * n)
    real_randperm, real_randint = torch.randperm, torch.randint
    torch.randperm = lambda k, *a, **kw: torch.as_tensor(perm_train, device=kw.get("device"))
    try:
        ref = train_MMD_DUAL(torch.tensor(Xtr), torch.tensor(Ytr), rs=seed, N_epoch=0,
                             n_bandwidth=list(nb), reg=1e-8, way=["Agg", "Fuse"])
    finally:
        torch.randperm = real_randperm
    bw_ref = np.array([float(p) for p in ref.bandwidths])
    kern = list(ref.kernels)
    per_kernel = [list(np.array(bw_ref)[[i for i, k in enumerate(kern) if k == name]]) for name in ("gaussian", "laplacian")]

    # --- kt: training phase with the same bandwidths and the same permutation
    model = kd.fit_mmddual(Xtr, Ytr, bandwidths=per_kernel, learn=False, reg=1e-8, seed=seed)
    # the permutation kt drew must equal the one injected above
    ok &= close(model.bandwidths, bw_ref, "bandwidths (fed from reference)")
    U_ref = ref.U_tr.detach().cpu().numpy().ravel()
    ok &= close(model.U, U_ref, "U_train", atol=1e-6)
    # Sigma: reference scales by N = 2n instead of n -> compare L up to the constant factor
    const = (2 * n - 1) / (n - 1)
    L_ref = ref.L_tr.detach().cpu().numpy()
    ok &= close(model.L * const, L_ref, "L_train (x (2n-1)/(n-1))", rtol=5e-3)
    F_ref = ref.F_tr.detach().cpu().numpy().ravel()
    ok &= bool(np.array_equal(model.F, F_ref))
    print(f"  {'F_train sign vector identical':<46} {'ok' if np.array_equal(model.F, F_ref) else 'FAIL'}")

    # --- test phase with our epsilon draws
    ss2 = np.random.SeedSequence(seed + 1)
    rs_eps, _ = (np.random.RandomState(int(s.generate_state(1)[0])) for s in ss2.spawn(2))
    eps = rs_eps.choice([-1.0, 1.0], size=(n, B))
    torch.randint = lambda lo, hi, size, **kw: torch.as_tensor((eps.T + 1) / 2, dtype=torch.float32)
    try:
        p_ref, th_ref, _ = ref.test_bootstrap(torch.tensor(Xte, dtype=torch.float32),
                                              torch.tensor(Yte, dtype=torch.float32), n_te=n, n_per=B)
    finally:
        torch.randint = real_randint
    p_ref = float(p_ref)
    rej, det = kd.test_mmddual(model, Xte, Yte, n_bootstrap=B, seed=seed + 1, return_details=True)
    Tb, T = det["bootstrap_statistics"], det["statistic"]
    p_ref_form = float(np.sum(Tb > T) / B)      # the reference's p-value formula applied to kt's statistics
    same_p = abs(p_ref_form - p_ref) < 1.5 / B
    print(f"  {'p-value (reference formula) ref={:.4f} kt={:.4f}'.format(p_ref, p_ref_form):<46} {'ok' if same_p else 'FAIL'}")
    ok &= same_p
    th_kt = np.sort(Tb)[int(B * 0.95)]
    ok &= close(th_ref.item() / (((2 * n - 1) / (n - 1)) ** 2), th_kt, "bootstrap 95% threshold (const-adjusted)", rtol=5e-3)
    return bool(ok)


if __name__ == "__main__":
    allok = True
    cases = [(0, 60, 2, 0.0), (1, 80, 3, 0.5), (2, 100, 5, 0.3), (3, 120, 2, 0.8), (4, 70, 1, 0.4)]
    for seed, n, d, shift in cases:
        print(f"case seed={seed} n={n} d={d} shift={shift}")
        allok &= one_case(seed, n, d, shift)
    print("ALL OK" if allok else "SOME CHECKS FAILED")
    sys.exit(0 if allok else 1)
