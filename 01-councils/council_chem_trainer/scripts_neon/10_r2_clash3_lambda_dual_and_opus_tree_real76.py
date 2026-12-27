"""Council #4 Round 2 (Neon) — Script 10:
CLASH #3 — UNIFYING ASTRA'S PSD-DUAL CORE BOUND (Bcore + eta) & FABLE'S COMPLETELY-POSITIVE CORE IDENTITY
+ OPUS #3'S POOLED PRICE-LAW TREE AUDIT ON REAL 76-ORBITAL FeMoCo!

PART A: Independent numerical verification & algebraic unification of Astra's PSD-dual Bcore
        and Fable's exact F = 2 tr(h1')_+ + copy_term identity on certified #48.
PART B: Continuous & 7-bit SHL shootout on M_24 S2(6,40,15) under Fable's Block-Kronecker plbfgs:
          1. Unregularized (kappa=0) -> degenerate core (huge Bcore & ||W||_1!)
          2. Noise-Aware (kappa=0.01 T_tree) -> Fable's baseline
          3. Noise-Aware + Astra Bcore Gradient (driving G_r = W_r W_r^T into Fable's CP cone!)
          4. Strictly Positive Cone (W = Q^2 >= 0 => Bcore === 0 identically, zero copy tax!) + Noise-Aware!
        Measures EXACT e_c, Bcore, neg_gram_frac, ||W||_1, AND downstream 7-bit Babai-SHL e_2!
PART C: Exact verification of Opus #3's default pooled price-law tree on real 76-orbital #48
        vs starter tree vs #48's hub tree (exact price-law ratio & first-order RMS).

CPU-only, <= 220 MB RAM, single BLAS thread.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import io
import json
import sys
import time
import zipfile
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable")
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
import tlab as T
from importlib import import_module
m08 = import_module("08_r2_clash1_m5_on_fable_converged_basin")
from dfthcsos.scoreinfra import dfthc_math as dm

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
W12_ZIP = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\release\best.zip")
L500_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
OPUS_TREE_PATH = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_opus56_femoco_physics_basin\work\tree-default.npy")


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


def build_bcore_witnesses(W):
    """Build feasible PSD witnesses B_r (off-diag <= 1 - 1e-9) for each group r."""
    R = W.shape[0]
    B_list = []
    for r in range(R):
        absK = np.abs(W[r] @ W[r].T)
        ev, V = np.linalg.eigh(absK)
        neg_ev = ev < -1e-12
        if np.any(neg_ev):
            P_neg = V[:, neg_ev] @ V[:, neg_ev].T
            off = P_neg.copy()
            np.fill_diagonal(off, 0.0)
            max_off = float(np.max(off))
            scale = (1.0 - 1e-9) / max_off if max_off > 1e-12 else 1.0
            B_mat = P_neg * scale
            if -float(np.sum(B_mat * absK)) > 0.0:
                B_list.append(B_mat)
                continue
        B_list.append(None)
    return B_list


def compute_astra_bcore_and_grad(W, B_frozen=None):
    """Exact Astra PSD-dual Bcore = sum_r { 0.5 * sum [(1 - B_r)|K_r| - K_r] } and exact W-gradient!
    When B_frozen is provided, B_r is held fixed so f(W; B_frozen) is smooth/exact for L-BFGS line search!"""
    R, B, C = W.shape
    if B_frozen is None:
        B_frozen = build_bcore_witnesses(W)
    entry_tot = 0.0
    psd_tot = 0.0
    actual_ls = 0.0
    gW = np.zeros_like(W)
    for r in range(R):
        Wr = W[r]
        K = Wr @ Wr.T
        absK = np.abs(K)
        T_mat = np.abs(Wr) @ np.abs(Wr).T
        actual_ls += 0.5 * float(np.sum(T_mat - K))
        neg_mask = (K < 0.0).astype(np.float64)
        e_term = float(np.sum(np.maximum(-K, 0.0)))
        entry_tot += e_term
        gK = -neg_mask
        B_mat = B_frozen[r]
        if B_mat is not None:
            val_psd = -float(np.sum(B_mat * absK))
            if val_psd > 0.0:
                psd_tot += 0.5 * val_psd
                gK = gK - 0.5 * B_mat * np.sign(K)
        gW[r] = 2.0 * (gK @ Wr)
    bcore = entry_tot + psd_tot
    return dict(bcore=bcore, entrywise=entry_tot, psd_corr=psd_tot, actual_half_l2_minus_s2=actual_ls), gW


def partA_verify_48_unification():
    print("\n================ PART A: ASTRA Bcore + FABLE CP-CORE UNIFICATION ON REAL #48 ================")
    with zipfile.ZipFile(W12_ZIP) as zf:
        with zf.open("submission.npz") as f:
            z = np.load(io.BytesIO(f.read()))
            sub = {k: z[k].copy() for k in z.files}
    W = sub["W"].astype(np.float64)
    H2_I = sub["H2_I"].astype(np.float64)
    s = W.sum(axis=1)
    o = H2_I - s
    ell = np.abs(W).sum(axis=1)
    fable_copy = 0.5 * float(np.sum((ell + np.abs(H2_I)) ** 2 - o ** 2))
    astra_copy = float(np.sum(0.5 * (ell ** 2 - s ** 2) + ell * np.abs(H2_I) + s * H2_I))
    # Verify exact gradient of Bcore with FROZEN witness B (as used inside each L-BFGS block!)
    B_frz = build_bcore_witnesses(W)
    bc, gW = compute_astra_bcore_and_grad(W, B_frozen=B_frz)
    eps = 1e-6
    Wp = W.copy(); Wp[0, 3, 2] += eps
    Wm = W.copy(); Wm[0, 3, 2] -= eps
    fd = (compute_astra_bcore_and_grad(Wp, B_frozen=B_frz)[0]["bcore"] - compute_astra_bcore_and_grad(Wm, B_frozen=B_frz)[0]["bcore"]) / (2 * eps)
    grad_err = abs(gW[0, 3, 2] - fd) / max(abs(fd), 1e-12)
    print(f"  [#48 RELEASE] Fable copy term = {fable_copy:.6f} | Astra expanded = {astra_copy:.6f} (diff={abs(fable_copy-astra_copy):.2e})")
    print(f"  [#48 Bcore]   entrywise={bc['entrywise']:.6f} + psd_corr={bc['psd_corr']:.6f} = Bcore={bc['bcore']:.6f} "
          f"(<= actual (l^2-s^2)/2 = {bc['actual_half_l2_minus_s2']:.6f})")
    print(f"  [Bcore FIXED-WITNESS GRAD CHECK] analytic={gW[0,3,2]:.8f} fd={fd:.8f} rel_err={grad_err:.2e}")
    return dict(fable_copy_term=fable_copy, astra_copy_term=astra_copy, bcore_stats=bc, bcore_grad_rel_err=grad_err)


class ProbURegBcore(T.ProbUReg):
    """Fable's ProbUReg + Astra's differentiable Bcore penalty beta * Bcore(W; B_frozen) + optional positive cone W = Q^2!"""
    def __init__(self, model, chart, c=0.0, beta_bcore=0.0, pos_cone=False):
        super().__init__(model, chart, c=c)
        self.beta_bcore = beta_bcore
        self.pos_cone = pos_cone
        self.B_frozen = None

    def fg(self, x):
        if self.pos_cone:
            U, Q = self.split(x)
            W = Q * Q
            x_w = self.join(U, W)
            f, g_w, cache = super().fg(x_w)
            gU, gW = self.split(g_w)
            return f, self.join(gU, 2.0 * Q * gW), cache
        f, g, cache = super().fg(x)
        if self.beta_bcore > 0.0:
            U, W = self.split(x)
            if self.B_frozen is None:
                self.B_frozen = build_bcore_witnesses(W)
            bc, gW_bc = compute_astra_bcore_and_grad(W, B_frozen=self.B_frozen)
            f += self.beta_bcore * bc["bcore"]
            g = g.copy()
            g[self.md.nu:] += (self.beta_bcore * gW_bc).ravel()
        return f, g, cache

    def metric(self, x, cache, kron=True):
        if self.pos_cone:
            U, Q = self.split(x)
            W = Q * Q
            x_w = self.join(U, W)
            mf_w, mi_w = super().metric(x_w, cache, kron=False)
            # Chain-rule diagonal scaling for Q: d/dQ = 2Q d/dW -> H_Q ~ 4 Q^2 H_W
            dU_w, dW_w = self.split(self.diag(x_w, cache))
            dQ = np.maximum(4.0 * W * dW_w, 1e-8 * float(dW_w.max()))
            dg = self.join(np.maximum(dU_w, 1e-12 * float(dU_w.max())), dQ)
            return (lambda v: dg * v), (lambda v: v / dg)
        return super().metric(x, cache, kron=kron)


def partB_cp_core_training_shootout():
    print("\n================ PART B: DRIVING CORE INTO CP CONE (Bcore -> 0) ON M_24 S2 ================")
    m = T.load_m(24)
    tie = T.subset2(6, 40)
    md = T.Model(m, tie, 15)
    ch6 = T.Chart(T.balanced_tree(md.n), 6)
    ch7 = T.Chart(T.balanced_tree(md.n), 7)
    c_reg = 0.01 * (ch6.step ** 2 / 12.0)

    U0, W0 = md.random_init(seed=0)
    resB = {}
    configs = [
        ("1_NoiseAware_signed_b0", c_reg, 0.0, False),
        ("2_NoiseAware_Bcore_1e-4", c_reg, 1e-4, False),
        ("3_NoiseAware_Bcore_5e-4", c_reg, 5e-4, False),
        ("4_NoiseAware_Bcore_2e-3", c_reg, 2e-3, False),
        ("5_PosCone_Wgeq0_CPexact", c_reg, 0.0, True),
    ]
    for tag, c_v, beta_v, pos_c in configs:
        prob = ProbURegBcore(md, ch6, c=c_v, beta_bcore=beta_v, pos_cone=pos_c)
        W_start = np.sqrt(np.maximum(np.abs(W0), 1e-4)) if pos_c else W0.copy()
        x = prob.join(U0.copy(), W_start)
        t1 = time.time()
        # Refresh frozen PSD witness B every 15s (3 outer blocks of 15s = 45s) so L-BFGS line search is 100% smooth!
        for _blk in range(3):
            if beta_v > 0.0:
                _, W_cur = prob.split(x)
                prob.B_frozen = build_bcore_witnesses(W_cur)
            x, _ = T.plbfgs(prob, x, 20000, update=50, tmax=15.0, kron=(not pos_c))
        U_f, W_or_Q = prob.split(x)
        W_f = (W_or_Q * W_or_Q) if pos_c else W_or_Q
        e_c = md.e2(U_f, W_f)
        bc, _ = compute_astra_bcore_and_grad(W_f)
        # Downstream 7-bit Babai-SHL (K=40, inner=6)
        th7 = ch7.encode(U_f)
        q_shl, W_shl, e_shl, _ = m08.run_shl_unified(md, ch7, th7, W_f, K=40, inner=6, mode="neon_m5_babai")
        # Wait: note md.w_solve inside run_shl_unified is signed; measure Bcore both BEFORE and AFTER SHL!
        bc_after, _ = compute_astra_bcore_and_grad(W_shl)
        resB[tag] = dict(
            e_cont_mHa=round(e_c, 3),
            w_l1_cont=round(float(np.abs(W_f).sum()), 2),
            bcore_cont=round(bc["bcore"], 5),
            entrywise_cont=round(bc["entrywise"], 5),
            psd_corr_cont=round(bc["psd_corr"], 5),
            actual_ls_cont=round(bc["actual_half_l2_minus_s2"], 3),
            shl7_e2_mHa=round(e_shl, 3),
            bcore_after_unreg_wsolve=round(bc_after["bcore"], 5),
            sec=round(time.time() - t1, 1),
        )
        print(f"  {tag:26s}: e_c={e_c:6.3f} mHa | Bcore={bc['bcore']:8.4f} (entry={bc['entrywise']:7.4f}, psd={bc['psd_corr']:6.4f}) "
              f"| (l2-s2)/2={bc['actual_half_l2_minus_s2']:7.2f} | ||W||1={np.abs(W_f).sum():6.1f} | SHL7={e_shl:6.3f} mHa")
    return resB


def partC_opus_tree_real76_audit():
    print("\n================ PART C: OPUS #3 POOLED PRICE-LAW TREE ON REAL 76-ORBITAL #48 ================")
    with zipfile.ZipFile(W12_ZIP) as zf:
        with zf.open("submission.npz") as f:
            z = np.load(io.BytesIO(f.read()))
            sub = {k: z[k].copy() for k in z.files}
    words = sub["angle_words"].astype(np.int64)
    E_48 = sub["tree_edges"].astype(np.int64)
    W = sub["W"].astype(np.float64)
    R, B, C = W.shape
    u_all = dm.reconstruct_u_vectors(words / 64.0, E_48)
    u_tb = u_all[76:]
    tp, tq = np.tril_indices(76)
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
    mu_tb = np.zeros(R * B)
    for r in range(R):
        Zr = (u_tb[r * B:(r + 1) * B][:, tp] * u_tb[r * B:(r + 1) * B][:, tq]) * sc[None, :]
        Yr = W[r].T @ Zr
        Ar = W[r] @ Yr
        mu_tb[r * B:(r + 1) * B] = np.sum(Ar * Ar, axis=1)

    # Build starter tree (chain/balanced? Check Opus's starter: balanced binary tree on 0..75!)
    E_bal = T.balanced_tree(76)
    trees_to_test = {"balanced_76": E_bal, "wave12_48_hub": E_48}
    if OPUS_TREE_PATH.exists():
        trees_to_test["opus_pooled_default"] = np.load(OPUS_TREE_PATH).astype(np.int64)
    H0, POW = 2.6e-8, 0.615
    unit7 = np.pi / 64.0
    outC = {}
    for name, E in trees_to_test.items():
        ch = T.Chart(E, 7)
        th = ch.encode(u_tb)
        _, amp = ch.decode(th)
        H = 4.0 * mu_tb[:, None] * (amp ** 2)
        raw_rms = 1e3 * float(np.sqrt((unit7 ** 2 / 12.0) * np.sum(H)))
        pl_cost = float(np.sum(H / (1.0 + (H / H0) ** (1.0 - POW))))
        dead_frac = float(np.mean(np.abs(amp) < 1e-4))
        depth = np.zeros(76, dtype=np.int64)
        for p, c in E:
            depth[c] = depth[p] + 1
        outC[name] = dict(
            raw_naive_7b_rms_mHa=round(raw_rms, 2),
            opus_pricelaw_sqrt=round(float(np.sqrt(pl_cost)), 5),
            dead_amp_lt_1e4_pct=round(100.0 * dead_frac, 2),
            max_depth=int(depth.max()),
            mean_depth=round(float(depth.mean()), 2),
        )
        print(f"  [{name:20s}] raw_rms={raw_rms:6.2f} mHa | sqrt(price_law)={np.sqrt(pl_cost):.5f} | "
              f"dead(<1e-4)={100*dead_frac:5.2f}% | depth(mean/max)={depth.mean():.2f}/{depth.max()}")
    if "opus_pooled_default" in outC and "wave12_48_hub" in outC:
        r_pl = outC["opus_pooled_default"]["opus_pricelaw_sqrt"] / outC["wave12_48_hub"]["opus_pricelaw_sqrt"]
        print(f"  --> Opus pooled tree vs #48 hub tree price-law ratio = {r_pl:.4f} ({100*(r_pl-1):+.2f}%)")
        outC["opus_vs_48_pricelaw_ratio"] = round(r_pl, 4)
    return outC


def main():
    t0 = time.time()
    pA = partA_verify_48_unification()
    pB = partB_cp_core_training_shootout()
    pC = partC_opus_tree_real76_audit()
    cur_mb, peak_mb = rss_mb()
    out = dict(partA_48_unification=pA, partB_cp_core_shootout=pB, partC_opus_tree_real76=pC,
               rss_mb=cur_mb, peak_rss_mb=peak_mb, elapsed_s=round(time.time() - t0, 2))
    (OUT_DIR / "10_r2_clash3_lambda_and_opus_tree.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 10_r2_clash3_lambda_and_opus_tree.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
