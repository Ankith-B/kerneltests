"""Parity check: kt.dual (MMD-DUAL) against the authors' reference package, with explained differences.

Reference: https://github.com/yeager20001118/MMD-HSIC-DUAL (MIT, Copyright (c) 2025 Xunye Tian). Point DUAL_REF at a
checkout (the directory containing ``MMD_DUAL/``); the commit used is printed:

    DUAL_REF=/path/to/MMD-HSIC-DUAL python check_dual_vs_reference.py

The reference draws random numbers with torch, which NumPy cannot reproduce, so *our* draws are injected (patching
``torch.randperm`` / ``torch.randint``). The reference computes in float32; the checks that depend on that are
compared at relative tolerance and the formula checks are done on its functions in float64.

Four stages:
  A  exact formula parity in float64: reference ``mmd_u(need_h=True)`` vs kt h-matrix and U (expect ~1e-15).
  B  Sigma (paper Eq. 3) at the reference's own scale, and L, on a well-conditioned kernel set (c = 4).
  C  KNOWN DIFFERENCE, checked as a prediction: the reference's *training-time* U (``mmd_u(need_h=False)``, used for
     F_train and the training objective) is biased relative to its test-time U by 2S/(n(n-1)) - 2S/n^2 where S is the
     off-diagonal sum of K_XY; kt follows the paper (Eq. 1, unbiased) throughout.
  D  end-to-end test phase with identical training outputs (L, F) fed to both sides, same bootstrap signs: statistic,
     bootstrap quantile and p-value (reference formula).
"""
import os, sys, subprocess
import numpy as np

REF = os.environ.get("DUAL_REF")
if not REF or not os.path.isdir(os.path.join(REF, "MMD_DUAL")):
    sys.exit("Set DUAL_REF to a checkout of yeager20001118/MMD-HSIC-DUAL (directory containing MMD_DUAL/).")
sys.path.insert(0, REF)
if not hasattr(np, "float_"):        # the reference uses np.float_, removed in NumPy 2.0
    np.float_ = np.float64
import torch
from MMD_DUAL.MMD_DUAL import train_MMD_DUAL
from MMD_DUAL import utils_MMD_DUAL as ru
from kt import dual as kd

try:
    print("reference commit:", subprocess.check_output(["git", "-C", REF, "rev-parse", "HEAD"], text=True).strip())
except Exception:
    pass
print("numpy", np.__version__, "torch", torch.__version__)
FAILS = []


def check(ok, label, detail=""):
    print(f"  [{'ok' if ok else 'FAIL'}] {label} {detail}")
    if not ok:
        FAILS.append(label)


def relerr(a, b, atol=0.0):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.max(np.abs(a - b) / (np.abs(b) + atol + 1e-300)))


def stage_a(seed):
    rng = np.random.default_rng(seed)
    n = 40 + 10 * seed
    X, Y = rng.standard_normal((n, 3)), rng.standard_normal((n, 3)) * 1.2 + 0.2
    Z = torch.tensor(np.vstack([X, Y]), dtype=torch.float64)
    D = torch.cdist(Z, Z)
    worst_u = worst_h = 0.0
    for name, bw in (("gaussian", 0.7), ("gaussian", 2.5), ("laplacian", 1.1), ("laplacian", 4.0)):
        K = ru.kernel_matrix(name, torch.tensor(bw, dtype=torch.float64), dist=D)
        u_ref, h_ref = ru.mmd_u(K, n, n, need_h=True)
        H = kd._stack_mmd(np, D.numpy(), [name], np.array([bw]), n)[0]
        worst_h = max(worst_h, relerr(H, h_ref.numpy(), atol=1e-300))
        worst_u = max(worst_u, relerr(kd._U(np, H[None])[0], u_ref.item()))
    check(worst_h < 1e-12 and worst_u < 1e-12, f"A seed={seed}: h-matrix and U vs reference (float64)",
          f"max rel err h={worst_h:.1e} U={worst_u:.1e}")


def stage_bcd(seed, n, d, shift, B=400, nb=(2, 2)):
    rng = np.random.default_rng(seed)
    Xtr = rng.standard_normal((n, d)); Ytr = rng.standard_normal((n, d)) * 1.2 + shift
    Xte = rng.standard_normal((n, d)); Yte = rng.standard_normal((n, d)) * 1.2 + shift
    ss = np.random.SeedSequence(seed)
    _, s_null = (np.random.RandomState(int(s.generate_state(1)[0])) for s in ss.spawn(2))
    perm = s_null.permutation(2 * n)
    real_randperm, real_randint = torch.randperm, torch.randint
    torch.randperm = lambda k, *a, **kw: torch.as_tensor(perm, device=kw.get("device"))
    recorded, orig_sigma = [], ru.DUAL.compute_Sigma        # the reference clears its data after fitting: record Sigma
    def recording_sigma(self, *a, **k):
        out = orig_sigma(self, *a, **k); recorded.append(out.detach().cpu().numpy().astype(float)); return out
    ru.DUAL.compute_Sigma = recording_sigma
    try:
        ref = train_MMD_DUAL(torch.tensor(Xtr), torch.tensor(Ytr), rs=seed, N_epoch=0, n_bandwidth=list(nb),
                             reg=1e-8, way=["Agg", "Fuse"])
    finally:
        torch.randperm = real_randperm; ru.DUAL.compute_Sigma = orig_sigma
    Sigma_ref = recorded[-1]                                  # the call that produced L_tr
    bws = np.array([float(p.detach()) for p in ref.bandwidths]); kern = list(ref.kernels)
    per_kernel = [list(bws[[i for i, k in enumerate(kern) if k == nme]]) for nme in ("gaussian", "laplacian")]
    model = kd.fit_mmddual(Xtr, Ytr, bandwidths=per_kernel, learn=False, reg=1e-8, seed=seed)
    check(np.allclose(model.bandwidths, bws, rtol=1e-6), f"seed={seed}: bandwidths fed from reference identical")

    # ---- B: Sigma at the reference's scale, and L
    Z = np.vstack([Xtr, Ytr]); D = kd.cdist(Z, Z)
    H0 = kd._stack_mmd(np, D[np.ix_(perm, perm)], model.names, model.bandwidths, n)
    ratio = ((n - 1) / (2 * n - 1)) ** 2            # reference uses N = 2n in n^2 / C(N,2)^2
    Sigma_expect = ratio * kd._sigma(np, H0, 0.0) + 1e-8 * np.eye(len(bws))
    e32 = relerr(Sigma_ref, Sigma_expect)
    print(f"      (informational: the reference's float32 pipeline agrees with Eq. 3 to {e32:.1e}; it sums ~n^2 products in float32)")
    # strict check: feed the reference's own compute_Sigma float64 inputs, so only its final float32 storage rounding remains
    k_b_pair = [(k, torch.tensor(float(b), dtype=torch.float64)) for k, b in zip(kern, bws)]
    m64 = ru.DUAL(torch.tensor(Xtr), torch.tensor(Ytr), list(nb), k_b_pair, 1e-8, True)
    torch.randperm = lambda k, *a, **kw: torch.as_tensor(perm, device=kw.get("device"))
    try:
        Sigma64 = m64.compute_Sigma().detach().cpu().numpy().astype(float)
    finally:
        torch.randperm = real_randperm
    e = relerr(Sigma64, Sigma_expect)
    check(e < 1e-6, f"B seed={seed}: Sigma (paper Eq. 3 at the reference scale) vs reference, float64 inputs", f"max rel err {e:.1e}")
    cond = np.linalg.cond(Sigma_ref)
    L_ref = ref.L_tr.detach().cpu().numpy().astype(float)
    e = relerr(model.L * ((2 * n - 1) / (n - 1)), L_ref, atol=1e-3)
    check(e < 2e-2 or cond > 1e6, f"B seed={seed}: L = Sigma^-1/2 (scale-adjusted) vs reference (float32)",
          f"max rel err {e:.1e}, cond(Sigma)={cond:.1e}")

    # ---- C: known difference in the training-time U, as a quantitative prediction
    U_ref = ref.U_tr.detach().cpu().numpy().ravel().astype(float)
    bias = []
    for name, bw in zip(model.names, model.bandwidths):
        K = kd._k(np, D, name, bw)
        Kxy = K[:n, n:].copy(); np.fill_diagonal(Kxy, 0); S = Kxy.sum()
        bias.append(2 * S / (n * (n - 1)) - 2 * S / (n * n))
    e = relerr(U_ref, model.U + np.array(bias), atol=1e-6)
    check(e < 2e-3, f"C seed={seed}: reference training U = kt U + predicted bias 2S/(n(n-1)) - 2S/n^2", f"max rel err {e:.1e}")
    F_ref = ref.F_tr.detach().cpu().numpy().ravel()
    F_pred = kd._sgn(model.L @ (model.U + np.array(bias)))
    print(f"      (signs: kt F_train == reference F_train: {np.array_equal(model.F, F_ref)};"
          f" reference F_train explained by the biased U: {np.array_equal(F_pred, F_ref)})")

    # ---- D: end-to-end test phase, identical training outputs, same bootstrap signs
    ref.L_tr = torch.tensor(model.L, dtype=torch.float32)
    ref.F_tr = torch.tensor(model.F[:, None], dtype=torch.float32)
    ss2 = np.random.SeedSequence(seed + 1)
    rs_eps, _ = (np.random.RandomState(int(s.generate_state(1)[0])) for s in ss2.spawn(2))
    eps = rs_eps.choice([-1.0, 1.0], size=(n, B))
    torch.randint = lambda lo, hi, size, **kw: torch.as_tensor((eps.T + 1) / 2, dtype=torch.float32)
    try:
        p_ref, th_ref, t_over = ref.test_bootstrap(torch.tensor(Xte, dtype=torch.float32),
                                                   torch.tensor(Yte, dtype=torch.float32), n_te=n, n_per=B)
    finally:
        torch.randint = real_randint
    _, det = kd.test_mmddual(model, Xte, Yte, n_bootstrap=B, seed=seed + 1, return_details=True)
    T_ref = float(t_over) * n ** 2 * len(bws)
    e_T = relerr(det["statistic"], T_ref, atol=1e-9)
    Tb = det["bootstrap_statistics"]
    p_kt = float(np.sum(Tb > det["statistic"]) / B)
    th_kt = float(np.sort(Tb)[int(B * 0.95)])
    check(e_T < 5e-3, f"D seed={seed}: test statistic T (same L, F, signs)", f"ref {T_ref:.6g} kt {det['statistic']:.6g} rel err {e_T:.1e}")
    check(abs(float(p_ref) - p_kt) <= 2.0 / B, f"D seed={seed}: p-value, reference formula", f"ref {float(p_ref):.4f} kt {p_kt:.4f}")
    check(relerr(th_kt, float(th_ref), atol=1e-9) < 5e-3, f"D seed={seed}: bootstrap 95% quantile", f"ref {float(th_ref):.6g} kt {th_kt:.6g}")


if __name__ == "__main__":
    print("Stage A: exact formulas")
    for s in range(4):
        stage_a(s)
    cases = [(0, 60, 2, 0.0), (1, 80, 3, 0.5), (2, 100, 5, 0.3), (3, 120, 2, 0.8), (4, 70, 1, 0.4), (5, 90, 4, 0.6)]
    for seed, n, d, shift in cases:
        print(f"Stages B-D: seed={seed} n={n} d={d} shift={shift}")
        stage_bcd(seed, n, d, shift)
    print(f"{len(FAILS)} FAILED CHECKS" if FAILS else "ALL CHECKS PASSED")
    sys.exit(1 if FAILS else 0)
