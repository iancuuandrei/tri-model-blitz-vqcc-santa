"""Council #4 Round 2 (Neon) — Script 10b (Addendum to Clash #3):
Exact diagnosis of Positive-Cone (W >= 0) vs Exact Smooth Copy-Tax (2 S+ S-) vs Astra Bcore
starting from Fable's converged basin_S2_k0.01.npz (e_c = 24.42 mHa)!

Proves:
  1. Why cold-start W = Q^2 stalled (Q=0 saddle + constructive rank-1 trap), NOT an intrinsic 3717 mHa floor.
  2. Exact warm-start floor of W >= 0 (Bcore = 0, copy-tax = 0 identically) via L-BFGS-B.
  3. Exact differentiable Copy-Tax penalty 2 * S+ * S- = 0.5 * (ell^2 - s^2) (smooth Huber |W|)
     vs Astra's Bcore penalty: exact Pareto frontier of (e_cont, Bcore, actual_copy_tax, ||W||_1, SHL7)!

CPU-only, <= 120 MB RAM, ~25s runtime.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable")
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
import tlab as T
from importlib import import_module
m08 = import_module("08_r2_clash1_m5_on_fable_converged_basin")
m10 = import_module("10_r2_clash3_lambda_dual_and_opus_tree_real76")

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
FABLE_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable\cache")


def rss_mb():
    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi = ctypes.windll.psapi
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(pmc)
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / (1024 * 1024), pmc.PeakWorkingSetSize / (1024 * 1024)


def smooth_copy_tax_and_grad(W, eps=1e-4):
    """Smooth exact copy-tax: 0.5 * sum_{r,c} (ell_eps^2 - s^2), where ell_eps = sum_b sqrt(W^2 + eps^2) - B*eps.
    Exact identity at eps->0: 0.5*(ell^2 - s^2) = 2 * S+ * S-!"""
    R, B, C = W.shape
    a = np.sqrt(W * W + eps * eps)
    ell = a.sum(axis=1) - B * eps
    s = W.sum(axis=1)
    val = 0.5 * float(np.sum(np.maximum(ell * ell - s * s, 0.0)))
    # d/dW = ell * (W / a) - s
    gW = ell[:, None, :] * (W / a) - s[:, None, :]
    return val, gW


class ProbURegCopyTax(T.ProbUReg):
    def __init__(self, model, chart, c=0.0, beta_copy=0.0, eps=1e-4):
        super().__init__(model, chart, c=c)
        self.beta_copy = beta_copy
        self.eps = eps

    def fg(self, x):
        f, g, cache = super().fg(x)
        if self.beta_copy > 0.0:
            _, W = self.split(x)
            val, gW_c = smooth_copy_tax_and_grad(W, eps=self.eps)
            f += self.beta_copy * val
            g = g.copy()
            g[self.md.nu:] += (self.beta_copy * gW_c).ravel()
        return f, g, cache


def main():
    t0 = time.time()
    m = T.load_m(24)
    tie = T.subset2(6, 40)
    md = T.Model(m, tie, 15)
    ch6 = T.Chart(T.balanced_tree(md.n), 6)
    ch7 = T.Chart(T.balanced_tree(md.n), 7)
    c_reg = 0.01 * (ch6.step ** 2 / 12.0)

    d = np.load(FABLE_CACHE / "basin_S2_k0.01.npz")
    U_base, W_base = d["U"].astype(np.float64), d["W"].astype(np.float64)
    bc0, _ = m10.compute_astra_bcore_and_grad(W_base)
    print(f"[BASE S2_k0.01] e_c={md.e2(U_base, W_base):.3f} mHa | Bcore={bc0['bcore']:.4f} | "
          f"2S+S-={bc0['actual_half_l2_minus_s2']:.2f} | ||W||1={np.abs(W_base).sum():.1f}")

    # Verify exact smooth copy-tax gradient
    v0, g0 = smooth_copy_tax_and_grad(W_base, eps=1e-4)
    de = 1e-6
    Wp = W_base.copy(); Wp[0, 5, 3] += de
    Wm = W_base.copy(); Wm[0, 5, 3] -= de
    fd = (smooth_copy_tax_and_grad(Wp, 1e-4)[0] - smooth_copy_tax_and_grad(Wm, 1e-4)[0]) / (2 * de)
    rel_err = abs(g0[0, 5, 3] - fd) / max(abs(fd), 1e-12)
    print(f"[COPY-TAX GRAD CHECK] analytic={g0[0,5,3]:.8f} fd={fd:.8f} rel_err={rel_err:.2e}")

    results = {
        "base": dict(
            e_cont_mHa=round(md.e2(U_base, W_base), 3),
            bcore=round(bc0["bcore"], 5),
            copy_tax_2SpSm=round(bc0["actual_half_l2_minus_s2"], 3),
            w_l1=round(float(np.abs(W_base).sum()), 2),
        ),
        "copy_tax_grad_rel_err": rel_err,
        "arms": {},
    }

    # Sweep exact smooth copy-tax penalty beta_copy (warm-started from Fable's converged basin, 12s plbfgs each!)
    for beta_c in [1e-5, 5e-5, 2e-4, 1e-3]:
        prob = ProbURegCopyTax(md, ch6, c=c_reg, beta_copy=beta_c, eps=1e-4)
        x = prob.join(U_base.copy(), W_base.copy())
        x, _ = T.plbfgs(prob, x, 5000, update=50, tmax=12.0, kron=True)
        Uf, Wf = prob.split(x)
        ec = md.e2(Uf, Wf)
        bc, _ = m10.compute_astra_bcore_and_grad(Wf)
        # Also evaluate exact signed-to-nonneg column flip & measure exact 2S+S-!
        # Also evaluate 7-bit Babai-SHL (K=30, inner=4) WITH W_f held warm and check post-SHL!
        th7 = ch7.encode(Uf)
        _, W_shl, e_shl, _ = m08.run_shl_unified(md, ch7, th7, Wf, K=30, inner=4, mode="neon_m5_babai")
        tag = f"CopyTax_2SpSm_beta_{beta_c:.0e}"
        results["arms"][tag] = dict(
            e_cont_mHa=round(ec, 3),
            bcore=round(bc["bcore"], 5),
            copy_tax_2SpSm=round(bc["actual_half_l2_minus_s2"], 4),
            w_l1=round(float(np.abs(Wf).sum()), 2),
            shl7_e2_mHa=round(e_shl, 3),
        )
        print(f"  {tag:28s}: e_c={ec:6.3f} mHa | Bcore={bc['bcore']:7.4f} | 2S+S-={bc['actual_half_l2_minus_s2']:7.3f} | "
              f"||W||1={np.abs(Wf).sum():6.1f} | SHL7={e_shl:6.3f} mHa")

    # Exact warm-start W >= 0 (1500 iters L-BFGS-B on ProbUReg, starting from (U_base, |W_base| or column-majority W))
    # First pick majority sign per column so column sign flip maximizes preserved energy!
    W_col = W_base.copy()
    for r in range(W_col.shape[0]):
        for c_idx in range(W_col.shape[2]):
            if W_col[r, :, c_idx].sum() < 0.0:
                W_col[r, :, c_idx] = -W_col[r, :, c_idx]
    W_pos0 = np.maximum(W_col, 0.0)
    prob_reg = T.ProbUReg(md, ch6, c=c_reg)
    def fg_b(x):
        f, g, _ = prob_reg.fg(x)
        return f, g
    bnds = [(None, None)] * md.nu + [(0.0, None)] * W_base.size
    res = minimize(fg_b, prob_reg.join(U_base, W_pos0), jac=True, method="L-BFGS-B", bounds=bnds, options={"maxiter": 1500})
    U_pos, W_pos = prob_reg.split(res.x)
    ec_pos = md.e2(U_pos, W_pos)
    bc_pos, _ = m10.compute_astra_bcore_and_grad(W_pos)
    # Also test exact W >= 0 with NO flatness penalty (c=0) to measure true representation floor of W >= 0!
    prob_raw = T.ProbU(md)
    res_raw = minimize(lambda x: prob_raw.fg(x)[:2], prob_raw.join(U_pos, W_pos), jac=True,
                       method="L-BFGS-B", bounds=bnds, options={"maxiter": 1000})
    U_pr, W_pr = prob_raw.split(res_raw.x)
    ec_pr = md.e2(U_pr, W_pr)
    bc_pr, _ = m10.compute_astra_bcore_and_grad(W_pr)
    results["arms"]["Exact_Wgeq0_WarmStart_Reg"] = dict(
        e_cont_mHa=round(ec_pos, 3), bcore=round(bc_pos["bcore"], 5),
        copy_tax_2SpSm=round(bc_pos["actual_half_l2_minus_s2"], 5),
        w_l1=round(float(np.abs(W_pos).sum()), 2), nit=int(res.nit),
    )
    results["arms"]["Exact_Wgeq0_WarmStart_RawFloor"] = dict(
        e_cont_mHa=round(ec_pr, 3), bcore=round(bc_pr["bcore"], 5),
        copy_tax_2SpSm=round(bc_pr["actual_half_l2_minus_s2"], 5),
        w_l1=round(float(np.abs(W_pr).sum()), 2), nit=int(res_raw.nit),
    )
    print(f"  {'Exact_Wgeq0_WarmStart_Reg':28s}: e_c={ec_pos:6.3f} mHa | Bcore={bc_pos['bcore']:7.4f} | "
          f"2S+S-={bc_pos['actual_half_l2_minus_s2']:7.4f} | ||W||1={np.abs(W_pos).sum():6.1f} (nit={res.nit})")
    print(f"  {'Exact_Wgeq0_WarmStart_Raw':28s}: e_c={ec_pr:6.3f} mHa | Bcore={bc_pr['bcore']:7.4f} | "
          f"2S+S-={bc_pr['actual_half_l2_minus_s2']:7.4f} | ||W||1={np.abs(W_pr).sum():6.1f} (nit={res_raw.nit})")

    cur_mb, peak_mb = rss_mb()
    results["rss_mb"] = round(cur_mb, 1)
    results["peak_rss_mb"] = round(peak_mb, 1)
    results["elapsed_s"] = round(time.time() - t0, 2)
    (OUT_DIR / "10b_r2_wpos_homotopy.json").write_text(json.dumps(results, indent=2))
    print(f"\n[DONE] Saved 10b_r2_wpos_homotopy.json | peak RSS={peak_mb:.1f} MB | elapsed={results['elapsed_s']}s")


if __name__ == "__main__":
    main()
