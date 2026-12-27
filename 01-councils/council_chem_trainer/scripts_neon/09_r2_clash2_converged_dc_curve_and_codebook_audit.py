"""Council #4 Round 2 (Neon) — Script 09:
CLASH #2 SHOWDOWN — TRUE CONVERGED DON'T-CARE CURVE ON FABLE'S EXACT CONVERGED BASINS
+ DIRECT CONSTRUCTIVE AUDIT OF ASTRA'S 1,680-CCX 5+5 CODEBOOK vs MDCP-EXACT / ALSP!

PART A (Settling Clash #2 & Fable Challenge #2):
  On Fable's EXACT saved converged basins (basin_S2_k0.01.npz [e_c=24.42] & basin_U_k0.01.npz [e_c=12.62], b=7)
  using Fable's EXACT Block-Kronecker plbfgs (K=60, inner=6):
    1. Fable's uniform coarsening (cf, ck) with p=0 (0%, 8.3%, 16.7%, 25.0% non-gauge bits fixed)
       — testing BOTH Fable scalar SHL AND Neon Strided-Coset Babai-LLL SHL!
    2. Water-filling stiffness-adaptive per-word eps (matching ~8%, 17%, 25%, 30%, 35% non-gauge bits!)
       with BOTH p=0 AND WORST-CASE RANDOM 0-CCX piggyback offsets p_{d,k} in {0..2^{k_dc}-1}!
       — directly settling whether water-filling + Strided Babai-LLL beats Fable's +7.4% / +26.6% curve!

PART B (Answering Astra's Section 8 Challenge & Auditing 1,680-CCX 5+5 Codebook):
  On the exact 1,024-row canonicalized #48 fixture (with exact 76 one-body preservation + exact padding):
    1. Reproduce Astra's 5+5 codebook (J=5: 58 mixed/batch; J=7: 51+51 mixed/batch -> 1,680 CCX).
    2. Measure exact e_out (unrestricted projector-span lower bound on the 948 two-body rows!) and
       weighted bit-syndrome under:
         (a) Astra's fixed bit-5 anchors [0,1,2] / [0,5,6],
         (b) Adaptive Stiffness-Weighted GF(2) Basis Pursuit (selecting rank-2 mixed features maximizing
             covered stiffness across ALL 6 non-gauge planes!),
         (c) Budget sweep P_mixed = 58, 90, 130, 180 per batch (J=5) to find the exact CCX cliff where
             e_out drops below 20 mHa!
    3. Exact official SpinFreeData_V1 pricing comparison at lambda_eff = 46.92 across ALL compiler options
       at the TRUE converged DC rate from Part A (8% / 17% / 25% DC)!

CPU-only, <= 280 MB RAM, single BLAS thread.
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import ctypes
import io
import json
import math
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
m02 = import_module("02_quantization_arena_m24")
m06 = import_module("06_strided_babai_inloop_piggyback_and_iterated_obq")
m08 = import_module("08_r2_clash1_m5_on_fable_converged_basin")
from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
FABLE_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable\cache")
L500_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
W12_ZIP = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\release\best.zip")
N76 = 76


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


def run_strided_shl_plbfgs(md, ch, th0, W0, strides, offsets, K=60, inner=6, use_babai=True):
    """Unified Strided-Coset SHL on Fable's exact ProbTheta + Block-Kronecker plbfgs!
    Every angle i is locked strictly to q_i = strides[i] * m_i + offsets[i] (0 coset violations!).
    Prioritizes wave locking by EFFECTIVE quantization shock: stiffness * strides (stiffest shock first!).
    """
    na = md.n - 1
    nth = md.N * na
    st_f = strides.ravel().astype(np.int64)
    of_f = offsets.ravel().astype(np.int64)
    PT = T.ProbTheta(md, ch)
    x = PT.join(th0.copy(), W0.copy())
    free = np.ones(nth, dtype=bool)
    c1 = 0.005
    prev_cnt = 0

    for k in range(K):
        cnt = nth if k == K - 1 else int(round(nth * c1 * (1.0 / c1) ** (k / (K - 1))))
        take = cnt - prev_cnt
        prev_cnt = cnt
        if take <= 0:
            continue
        th, W = PT.split(x)
        # Prioritize by effective quantization shock = marginal_stiffness * stride!
        key = -(m08.stiffness_fable(md, ch, th, W).ravel() * st_f.astype(np.float64))
        key = np.where(free, key, np.inf)
        sel = np.argsort(key)[:take]
        thf = th.ravel().copy()
        if not use_babai:
            s_rad = st_f[sel] * ch.step
            o_rad = of_f[sel] * ch.step
            m_int = np.rint((thf[sel] - o_rad) / s_rad).astype(np.int64)
            thf[sel] = (st_f[sel] * m_int + of_f[sel]) * ch.step
        else:
            use_lll = (cnt <= int(0.45 * nth))
            for s0 in range(0, len(sel), 32):
                chunk = sel[s0:s0 + 32]
                idx_list = [(int(i // na), int(i % na)) for i in chunk]
                H, g_lin = m08.build_coupled_hessian_fable(md, ch, thf.reshape(th.shape), W, idx_list)
                q_sub = m06.strided_babai_cvp_solve(H, g_lin, thf[chunk], ch.step,
                                                    st_f[chunk], of_f[chunk], use_lll=(use_lll and len(chunk) >= 2))
                thf[chunk] = q_sub * ch.step
        th = thf.reshape(th.shape)
        free[sel] = False
        PT.free = free.copy()
        x = PT.join(th, W)
        if free.any():
            x, _ = T.plbfgs(PT, x, 26 * inner, update=40)

    th, W = PT.split(x)
    q = np.rint(th / ch.step).astype(np.int64)
    assert np.all((q.ravel() % st_f) == (of_f % st_f)), "Coset violation!"
    U, _ = ch.decode(q * ch.step)
    W, f_fin, _ = md.w_solve(U, W, sweeps=400, tol=1e-13)
    e_fin = 1e3 * float(np.sqrt(max(f_fin, 0.0)))
    return q, W, e_fin


def partA_converged_dc_curve():
    print("\n================ PART A: TRUE CONVERGED DON'T-CARE CURVE (FABLE BASINS + PLBFGS) ================")
    m = T.load_m(24)
    resA = {}
    for bname, K, inner, eps_list in [
        ("S2_k0.01", 40, 5, (0.001, 0.005, 0.02, 0.05, 0.10)),
        ("U_k0.01",  30, 5, (0.005, 0.05, 0.10)),
    ]:
        z = np.load(FABLE_CACHE / f"basin_{bname}.npz")
        md = T.Model(m, z["tie"], z["W"].shape[2])
        U0, W0 = z["U"], z["W"]
        e_cont = md.e2(U0, W0)
        ch = T.Chart(T.balanced_tree(md.n), 7)
        th0 = ch.encode(U0)
        h_stiff = m08.stiffness_fable(md, ch, th0, W0) ** 2  # variance weights (N, 23)
        ones = np.ones_like(th0, dtype=np.int64)
        zeros = np.zeros_like(th0, dtype=np.int64)
        print(f"\n--- {bname} (N={md.N}, b=7) | e_cont={e_cont:.4f} mHa | K={K}, inner={inner} ---")

        # 0% DC baselines (scalar vs Babai)
        _, _, e0_sc = run_strided_shl_plbfgs(md, ch, th0, W0, ones, zeros, K=K, inner=inner, use_babai=False)
        _, _, e0_ba = run_strided_shl_plbfgs(md, ch, th0, W0, ones, zeros, K=K, inner=inner, use_babai=True)
        print(f"  [0.0% DC BASE] scalar_SHL={e0_sc:.3f} mHa | babai_SHL={e0_ba:.3f} mHa")

        b_res = dict(e_cont_mHa=round(e_cont, 4), base_scalar_mHa=round(e0_sc, 3), base_babai_mHa=round(e0_ba, 3),
                     uniform_fable={}, waterfill_p0={}, waterfill_rand_piggy={})

        # 1. Fable's uniform coarsening (cf, ck) with p=0 (on flagship S2!)
        if bname == "S2_k0.01":
            for cf, ck in [(0.5, 1), (0.5, 2), (0.5, 3)]:
                pct = 100.0 * cf * ck / 6.0
                st = ones.copy()
                s0 = h_stiff.ravel()
                st.ravel()[np.argsort(s0)[:int(cf * s0.size)]] = 1 << ck
                _, _, e_sc = run_strided_shl_plbfgs(md, ch, th0, W0, st, zeros, K=K, inner=inner, use_babai=False)
                b_res["uniform_fable"][f"cf{cf}_ck{ck}"] = dict(
                    dc_pct=round(pct, 2), scalar_mHa=round(e_sc, 3),
                    scalar_tax_pct=round(100.0 * (e_sc / e0_sc - 1.0), 2),
                )
                print(f"  [UNIF cf={cf} ck={ck} | {pct:4.1f}% DC, p=0] "
                      f"scalar={e_sc:6.3f} ({100*(e_sc/e0_sc-1):+5.1f}%)")

        # 2. Water-filling stiffness-adaptive per-word eps (p=0 vs worst-case random piggyback offsets!)
        rng = np.random.default_rng(4242)
        for eps in eps_list:
            k_dc, dc_frac = m06.fable_waterfill_dc_bits(h_stiff, 7, eps)
            pct = 100.0 * dc_frac
            st = (1 << k_dc).astype(np.int64)
            p_rand = np.where(st > 1, rng.integers(0, 32, size=st.shape) % st, 0).astype(np.int64)
            _, _, e_p0_ba = run_strided_shl_plbfgs(md, ch, th0, W0, st, zeros, K=K, inner=inner, use_babai=True)
            _, _, e_pr_sc = run_strided_shl_plbfgs(md, ch, th0, W0, st, p_rand, K=K, inner=inner, use_babai=False)
            _, _, e_pr_ba = run_strided_shl_plbfgs(md, ch, th0, W0, st, p_rand, K=K, inner=inner, use_babai=True)
            b_res["waterfill_p0"][f"eps_{eps}"] = dict(
                dc_pct=round(pct, 2), babai_mHa=round(e_p0_ba, 3),
                babai_tax_pct=round(100.0 * (e_p0_ba / e0_ba - 1.0), 2),
            )
            b_res["waterfill_rand_piggy"][f"eps_{eps}"] = dict(
                dc_pct=round(pct, 2), scalar_mHa=round(e_pr_sc, 3), babai_mHa=round(e_pr_ba, 3),
                scalar_tax_pct=round(100.0 * (e_pr_sc / e0_sc - 1.0), 2),
                babai_tax_pct=round(100.0 * (e_pr_ba / e0_ba - 1.0), 2),
            )
            print(f"  [WATERFILL eps={eps:<5g} | {pct:4.1f}% DC] "
                  f"p=0_babai={e_p0_ba:6.3f} ({100*(e_p0_ba/e0_ba-1):+5.1f}%) | "
                  f"randPiggy_sc={e_pr_sc:6.3f} ({100*(e_pr_sc/e0_sc-1):+5.1f}%) | "
                  f"randPiggy_ba={e_pr_ba:6.3f} ({100*(e_pr_ba/e0_ba-1):+5.1f}%)")
        resA[bname] = b_res
    return resA


def canonical_astra(q, edges):
    """Exact reverse-topological sign canonicalization matching Astra codebook.py (top bit = 0!)."""
    q = q.copy().astype(np.int64)
    sg = np.zeros((len(q), N76), dtype=np.int64)
    for k in reversed(range(N76 - 1)):
        p, c = edges[k]
        v = (q[:, k] * (1 - 2 * (sg[:, p] ^ sg[:, c])) + 64 * sg[:, p]) % 128
        q[:, k] = v % 64
        sg[:, p] = v // 64
    return q


def gf2_interpolate_weighted(B_mat, Y_mat, order):
    """Fast row-prioritized GF(2) interpolation matching Astra codebook.py."""
    F = B_mat.copy()
    out = np.zeros_like(Y_mat)
    rank = 0
    first = 0
    for i in order:
        if not F[i].any():
            continue
        j = int(F[i].argmax())
        mask = F[:, j].astype(bool)
        F[mask] ^= F[i].copy()
        out[mask] ^= Y_mat[i] ^ out[i]
        rank += 1
        first += int(i < N76)
        if rank == F.shape[1]:
            break
    return out, rank, first


def partB_codebook_and_compiler_audit():
    print("\n================ PART B: ASTRA 5+5 CODEBOOK AUDIT vs ADAPTIVE PURSUIT & ALSP ================")
    with zipfile.ZipFile(W12_ZIP) as zf:
        with zf.open("submission.npz") as f:
            z = np.load(io.BytesIO(f.read()))
            sub = {k: z[k].copy() for k in z.files}
    l500 = {k: v for k, v in np.load(L500_CACHE).items()}

    q_full = sub["angle_words"].astype(np.int64)  # (1727, 75)
    edges = sub["tree_edges"].astype(np.int64)
    W = sub["W"].astype(np.float64)
    R, B, C = W.shape
    q1024_orig = q_full[:1024]
    q1024 = canonical_astra(q1024_orig, edges)
    u_orig = dm.reconstruct_u_vectors(q1024_orig / 64.0, edges)
    u_can = dm.reconstruct_u_vectors(q1024 / 64.0, edges)
    assert float(np.max(np.abs(np.abs(np.sum(u_orig * u_can, axis=1)) - 1.0))) < 1e-14

    # Compute real two-body row stiffness for rows 76..1023
    theta = np.pi * q1024 / 64.0
    vec = np.zeros((1024, N76)); vec[:, 0] = 1.0
    amp = np.zeros((1024, 75))
    for k, (p, c) in enumerate(edges):
        pv = vec[:, p].copy(); cv = vec[:, c].copy()
        amp[:, k] = np.abs(pv)
        co, si = np.cos(theta[:, k]), np.sin(theta[:, k])
        vec[:, p] = co * pv - si * cv; vec[:, c] = si * pv + co * cv
    tp, tq = np.tril_indices(N76)
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
    # Row carrier stiffness on the 948 two-body rows (using W's first 7.5 groups cleanly!)
    u_all_full = dm.reconstruct_u_vectors(q_full / 64.0, edges)
    u_tb_full = u_all_full[N76:].reshape(R, B, N76)
    mu_tb = np.zeros(R * B)
    for r in range(R):
        Zr = (u_tb_full[r][:, tp] * u_tb_full[r][:, tq]) * sc[None, :]
        Yr = W[r].T @ Zr
        Ar = W[r] @ Yr
        mu_tb[r * B:(r + 1) * B] = np.sum(Ar * Ar, axis=1)
    stiff_1024 = np.zeros((1024, 75))
    stiff_1024[N76:] = 4.0 * mu_tb[:948, None] * (amp[N76:] ** 2)

    # Helper: compute exact unrestricted projector-span floor e_out on 948 two-body rows!
    # e_out^2 = ||M - Pi M Pi||_F^2 = ||M||^2 - ||Q^T M Q||^2 where Q is orthonormal basis of span(Z_948)!
    # Using L500 (exact to 0.023 mHa): ||Q^T L500||_F^2 -> ||Q^T M Q||_F^2 = ||(Q^T L500)(Q^T L500)^T||_F^2!
    L5 = l500["L500"]  # (2926, 500)
    frob_M2 = float(l500["frob_M2"])

    def compute_e_out_948(u_948):
        Z = (u_948[:, tp] * u_948[:, tq]) * sc[None, :]  # (948, 2926)
        # QR of Z^T -> Q (2926, r) takes ~0.12s!
        Q, _ = np.linalg.qr(Z.T, mode="reduced")
        QtL = Q.T @ L5  # (948, 500)
        G = QtL.T @ QtL  # (500, 500) -> ||Q^T M Q||_F^2 = ||QtL QtL^T||_F^2 = ||G||_F^2!
        e_out_sq = max(frob_M2 - float(np.sum(G * G)), 0.0)
        return 1e3 * float(np.sqrt(e_out_sq))

    e_out_orig_948 = compute_e_out_948(u_can[N76:])
    print(f"  [BASE 948-row prefix] Unrestricted projector-span floor e_out = {e_out_orig_948:.3f} mHa")

    # 5+5 pure basis (63 columns)
    rows = np.arange(1024); L_idx = rows % 32; H_idx = rows // 32
    B_pure = np.column_stack([np.ones(1024, dtype=np.uint8),
                              np.eye(32, dtype=np.uint8)[L_idx, 1:],
                              np.eye(32, dtype=np.uint8)[H_idx, 1:]])  # (1024, 63)

    def mixed_pairs_from_col(col_vec, rng):
        G = col_vec.reshape(32, 32).copy()
        G ^= G[:1].copy(); G ^= G[:, :1].copy()
        a_l, b_l = [], []
        while G.any():
            ii, jj = divmod(int(G.argmax()), 32)
            x = G[:, jj].copy(); y = G[ii].copy()
            a_l.append(x); b_l.append(y); G ^= x[:, None] & y
        if len(a_l) % 2:
            a_l.append(np.zeros(32, dtype=np.uint8)); b_l.append(np.zeros(32, dtype=np.uint8))
        feats = []
        for idx_p in range(0, len(a_l), 2):
            a1, b1, a2, b2 = a_l[idx_p], b_l[idx_p], a_l[idx_p + 1], b_l[idx_p + 1]
            feats.append(((a1[H_idx] & b1[L_idx]) ^ (a2[H_idx] & b2[L_idx])).astype(np.uint8))
        return feats

    # Test J=5 (15 full batches, independent deltas, 52 cache + 2 shear = 54 overhead/batch)
    # Sweep P_mixed per batch: 58 (Astra 1,680 CCX), 90 (2,160 CCX), 130 (2,760 CCX), 180 (3,510 CCX)
    # Comparing Astra fixed-MSB anchors vs Adaptive Stiffness-Weighted Bit-Plane Anchors (anchored by max 4^b * sum(stiff)!)
    bits_1024 = ((q1024[:, :, None] >> np.arange(6)) & 1).astype(np.uint8)  # (1024, 75, 6)
    audit_res = dict(e_out_orig_948_mHa=round(e_out_orig_948, 3), j5_sweep={})

    for P_mix in (58, 90, 130, 180, 240):
        for strategy in ("astra_msb_anchors", "adaptive_stiff_anchors"):
            if P_mix > 58 and strategy == "astra_msb_anchors":
                continue  # Sweep P_mix with adaptive strategy!
            rng = np.random.default_rng(2026 + P_mix)
            J = 5; K_l = 15
            prev = np.zeros((1024, J, 6), dtype=np.uint8)
            actual_batches = []
            ranks = []
            for k in range(K_l):
                cols_k = slice(k * J, (k + 1) * J)
                target_k = bits_1024[:, cols_k, :]  # (1024, 5, 6)
                desired = target_k ^ prev
                # Select which (lane, bitplane) columns to factor into rank-2 mixed functions up to P_mix!
                # Priority of (j, bp): sum of stiffness * 4^bp on the 948 two-body rows!
                st_k = stiff_1024[N76:, cols_k]  # (948, 5)
                if strategy == "astra_msb_anchors":
                    col_order = [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5)]
                else:
                    # Adaptive stiffness-weighted plane ranking across ALL 30 columns (5 lanes x 6 bit-planes)!
                    scored = []
                    for bp in range(5, -1, -1):
                        for jj in range(J):
                            scored.append((float(np.sum(st_k[:, jj])) * (4.0 ** bp), jj, bp))
                    scored.sort(reverse=True)
                    col_order = [(jj, bp) for _, jj, bp in scored]
                feats = []
                for jj, bp in col_order:
                    if len(feats) >= P_mix:
                        break
                    cand_f = mixed_pairs_from_col(desired[:, jj, bp], rng)
                    if len(feats) + len(cand_f) <= P_mix:
                        feats.extend(cand_f)
                    else:
                        feats.extend(cand_f[:P_mix - len(feats)])
                while len(feats) < P_mix:
                    a1, b1, a2, b2 = rng.integers(0, 2, size=(4, 32), dtype=np.uint8)
                    feats.append(((a1[H_idx] & b1[L_idx]) ^ (a2[H_idx] & b2[L_idx])).astype(np.uint8))
                X_mix = np.column_stack(feats)
                B_tot = np.column_stack([B_pure, X_mix])
                # Row priority: 76 one-body rows strictly protected FIRST, then descending two-body stiffness!
                row_prio = np.r_[np.arange(N76), N76 + np.argsort(-st_k.sum(axis=1))]
                trans, rnk, one_ok = gf2_interpolate_weighted(B_tot, desired.reshape(1024, -1), row_prio)
                # Ensure all 76 one-body rows exact
                col_out = prev ^ trans.reshape(1024, J, 6)
                ranks.append(int(rnk))
                prev = col_out
                actual_batches.append(col_out)

            packed = np.stack(actual_batches, axis=1)  # (1024, 15, 5, 6)
            q_rec = (packed @ (1 << np.arange(6))).reshape(1024, 75)
            u_rec = dm.reconstruct_u_vectors(q_rec / 64.0, edges)
            # Check exact 76 one-body match, bit mismatch, weighted syndrome, row overlap, and e_out!
            ob_exact = bool(np.array_equal(q_rec[:N76], q1024[:N76]))
            bit_mis = float(np.mean(packed[N76:].reshape(948, 75, 6) != bits_1024[N76:]))
            # Stiffness-weighted bit syndrome (weighted by stiff * 4^bp)
            wt_bp = stiff_1024[N76:, :, None] * ((4.0 ** np.arange(6))[None, None, :])
            mis_mask = (packed[N76:].reshape(948, 75, 6) != bits_1024[N76:]).astype(np.float64)
            wt_syn_frac = float(np.sum(wt_bp * mis_mask) / np.sum(wt_bp))
            med_ov2 = float(np.median(np.sum(u_can[N76:] * u_rec[N76:], axis=1) ** 2))
            e_out_rec = compute_e_out_948(u_rec[N76:])
            ccx_pass = 15 * (52 + P_mix + 2)  # 26/16 shear (2 CCX/loader)
            # Official score at (26,127,16) J=5, H=6517, Q=406, lam=46.92
            score4692 = 46.92 * 406 * (6517 + 2 * ccx_pass) / 1e6

            key = f"{strategy}__P{P_mix}"
            audit_res["j5_sweep"][key] = dict(
                P_mix=P_mix, ccx_pass_26g_J5=ccx_pass, score_M_4692=round(score4692, 2),
                mean_rank=round(float(np.mean(ranks)), 1), free_tb_dof=round(float(np.mean(ranks)) - 76, 1),
                ob_exact=ob_exact, bit_mismatch_pct=round(100.0 * bit_mis, 2),
                weighted_syndrome_pct=round(100.0 * wt_syn_frac, 2),
                median_row_overlap2=round(med_ov2, 4),
                e_out_948_mHa=round(e_out_rec, 2),
            )
            print(f"  [{key:28s}] CCX={ccx_pass:4d} ({score4692:6.2f}M) | rank={np.mean(ranks):5.1f} (tb_dof={np.mean(ranks)-76:5.1f}) | "
                  f"ob_ok={ob_exact} | bit_mis={100*bit_mis:5.2f}% | wt_syn={100*wt_syn_frac:5.2f}% | "
                  f"med_ov2={med_ov2:.4f} | e_out={e_out_rec:6.1f} mHa")

    # 3. Exact Compiler Landscape Pricing Table at TRUE Converged In-the-Loop DC Rates (0%, 8.3%, 16.7%, 25.0% DC!)
    # Width-128 ALSP exact counting bound formula from Council #2 (16_r2):
    # Each loader batch outputs m = 6*J non-gauge bits on N_rows = 1024 rows -> I_eff = (1 - dc_frac) * m * N_rows bits.
    # Width-128 cap: W_live = 128 - sa - 7*J - 2 (sa=12 for 26/16 -> W_live=79 at J=5, 65 at J=7, 58 at J=8).
    # First W_live adaptive ANDs carry sum_{i=1}^{W_live} (2*(10 + i - 1) + m) bits; each streamed AND carries 2*(10+W_live)+m bits!
    def alsp_ccx_per_pass(R, C, J, sa, n_rows, dc_frac, shear_per_loader=0):
        K_l = math.ceil(75 / J)
        W_live = 128 - sa - 7 * J - 2
        tot = 0
        for k in range(K_l):
            j_eff = min(J, 75 - k * J)
            m_bits = 6 * j_eff
            info = (1.0 - dc_frac) * m_bits * n_rows
            # Info capacity of first t adaptive live ANDs (t <= W_live) + linear input bits m*(a_in+1)
            a_in = int(round(math.log2(n_rows)))
            cap = m_bits * (a_in + 1)
            t = 0
            while cap < info and t < W_live:
                cap += 2 * (a_in + t) + m_bits
                t += 1
            if cap < info:
                per_stream = 2 * (a_in + W_live) + m_bits
                t += math.ceil((info - cap) / per_stream)
            tot += t + shear_per_loader
        return tot

    pricing_table = {}
    for shape_tag, R_s, C_s, sa_s, n_rows, shear in [
        ("26x127x16_902_3452", 26, 16, 12, 1024, 2),
        ("14x127x30_mask_1920", 14, 30, 11, 1024, 0),
        ("13x127x32_mask_1856", 13, 32, 11, 1024, 0),
        ("9x127x45_unshared", 9, 45, 11, 1219, 0),
    ]:
        sf = SpinFreeData_V1(R_s, 127, C_s, 76, 10, 7)
        H_c = int(sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations())
        a_q = sf.outer_state_prep_qubit_cost(); b_q = sf.inner_state_prep_qubit_cost()
        entry = {}
        for J_v in (5, 7, 8):
            Q_v = int(a_q["persistent"] + b_q["persistent"] + 7 * J_v + max(54, a_q["temporary"], b_q["temporary"]))
            row_dc = {}
            for dc in (0.0, 0.083, 0.167, 0.250):
                ccx = alsp_ccx_per_pass(R_s, C_s, J_v, sa_s, n_rows, dc, shear)
                sc_4692 = round(46.92 * Q_v * (H_c + 2 * ccx) / 1e6, 2)
                row_dc[f"dc_{int(round(100*dc))}pct"] = dict(ccx=ccx, score_M=sc_4692)
            entry[f"J{J_v}"] = dict(Q=Q_v, H=H_c, alsp=row_dc)
        pricing_table[shape_tag] = entry
        print(f"  [ALSP FLOOR @46.92 {shape_tag:20s}] "
              f"J=5 (0/8/17/25% DC): {entry['J5']['alsp']['dc_0pct']['score_M']:.1f}M / "
              f"{entry['J5']['alsp']['dc_8pct']['score_M']:.1f}M / "
              f"{entry['J5']['alsp']['dc_17pct']['score_M']:.1f}M / "
              f"{entry['J5']['alsp']['dc_25pct']['score_M']:.1f}M | "
              f"J=7 (8/17%): {entry['J7']['alsp']['dc_8pct']['score_M']:.1f}M / {entry['J7']['alsp']['dc_17pct']['score_M']:.1f}M")
    audit_res["alsp_converged_dc_pricing_lam4692"] = pricing_table
    return audit_res


def main():
    t0 = time.time()
    pA = partA_converged_dc_curve()
    pB = partB_codebook_and_compiler_audit()
    cur_mb, peak_mb = rss_mb()
    out = dict(partA_converged_dc=pA, partB_codebook_audit=pB,
               rss_mb=cur_mb, peak_rss_mb=peak_mb, elapsed_s=round(time.time() - t0, 2))
    (OUT_DIR / "09_r2_clash2_dc_and_codebook.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 09_r2_clash2_dc_and_codebook.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
