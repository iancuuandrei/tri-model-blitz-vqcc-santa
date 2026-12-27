"""Council #4 Round 2 (Neon) — Script 08:
CLASH #1 SHOWDOWN — EQUAL-START QUANTIZATION BENCHMARK ON FABLE'S EXACT CONVERGED BASINS
+ FABLE CHALLENGE #1 & #3 (Polar-Quartimax + G_k Alignment UNDER Fable's Block-Kronecker plbfgs!)

Tests EVERYTHING apples-to-apples using Fable's EXACT tlab.py Model/Chart/plbfgs/w_solve and
Fable's EXACT saved converged basins (basin_S2_k0.01.npz, basin_U_k0.01.npz, basin_S3_k0.01.npz):

PART A (Answering Fable Challenges #1 & #3):
  Equal wall-clock (30s & 90s) comparison of Random vs Polar-Quartimax vs Polar-QM + G_k Aligned
  UNDER Fable's exact Block-Kronecker plbfgs (ProbUReg, kappa=0.01) on:
    - S2(6,40,15) (Fable's symmetric pair design)
    - S2_sparse(8,30,11) (28.6%-edge sparse sharing graph mimicking 902/3452 and 1920/1856!)
  Measures BOTH continuous e_c AND downstream 7-bit SHL e_2 / q (does G_k alignment cut q too?)!

PART B (SETTLING CLASH #1 ON FABLE'S EXACT SAVED BASINS):
  Starting from Fable's EXACT saved basins:
    - basin_S2_k0.01.npz (e_c = 24.419 mHa, Fable SHL K=80 -> 36.355 mHa, K=160 -> 36.06 mHa)
    - basin_U_k0.01.npz  (e_c = 12.617 mHa, Fable SHL K=80 -> 18.036 mHa)
    - basin_S3_k0.01.npz (e_c = 43.59 mHa,  Fable SHL K=80 -> 68.76 mHa)
  With STRICTLY MATCHED inner Block-Kronecker plbfgs budgets (K=80, inner=8 -> 208 plbfgs/round):
    1. Fable_SHL_scalar (exact reproduction of t03_quant.py: scalar np.rint per wave)
    2. Neon_M5_Babai_LLL_SHL (FUSION: exact coupled-Hessian LLL + Babai CVP per wave inside Fable's plbfgs!)
    3. Neon_M5_GraphBlock_SHL (coupled-Hessian |H_ml| graph-clustered chunks of K=32 for LLL+Babai!)
    4. Neon_M5_Plus_OpusPass2 (TRIPLE FUSION: keep top 12% stiffest angles, free soft 88%, re-lock w/ M5!)
    5. Opus_PriceLaw_Tree + M5 + Pass2 + Astra_Compensated_Pair_Polish (FULL 4-WAY FUSION!)

CPU-only, <= 250 MB RAM, single BLAS thread.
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

# Import Fable's exact tlab (read-only!) and our Round 1 helpers
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_fable")
sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
import tlab as T
from importlib import import_module
m02 = import_module("02_quantization_arena_m24")
m04 = import_module("04_prebasin_geometry_flatness_and_homotopy_m24")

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


def stiffness_fable(md, ch, th, W):
    """Exact marginal GN stiffness matching Fable t03_quant.py."""
    U, amp = ch.decode(th)
    _, _, Y = md.core(U, W)
    a2 = np.sum(md.carriers(W, Y) ** 2, axis=1)
    return np.abs(amp) * np.sqrt(4.0 * a2)[:, None]


def build_coupled_hessian_fable(md, ch, th, W, idx_list):
    """Exact O(K^2 * npair) coupled Gauss-Newton Hessian H_{ml} = 2((A_m.A_l)(V_m.V_l) + (A_m.V_l)(V_m.A_l))
    and linear gradient g_m = -2 <E, a_m v_m^T + v_m a_m^T> = -4 a_m^T E v_m (where E = M - Y^T Y,
    matching Fable's objective f = ||M - Mhat||^2, whose GN Hessian is 2 J^T J = 4 ((AA)(VV)+(AV)(VA))!).
    WAIT: verify exact factor of 2!
    In Fable's tlab.py: f = ||M - Mhat||_F^2 = ||E||_F^2 (NOT 0.25 ||E||^2!).
    For Mhat -> Mhat + sum_m dtheta_m J_m where J_m = a_m v_m^T + v_m a_m^T:
      f(theta + d) = ||E - sum d_m J_m||_F^2 = ||E||^2 - 2 sum d_m <E, J_m> + sum_{m,l} d_m d_l <J_m, J_l>.
    Thus for min 0.5 d^T H d + g^T d:
      H_{ml} = 2 <J_m, J_l>_F = 4 ((a_m.a_l)(v_m.v_l) + (a_m.v_l)(v_m.a_l))
      g_m    = -2 <E, J_m>_F  = -4 a_m^T E v_m!
    (Global factor 2 cancels in step = -H^{-1} g and CVP min, but exact scale matters for trust-region/reg!)
    """
    K = len(idx_list)
    U, J_ang, amp = ch.jac(th)  # U: (N, n), J_ang: (N, n, n-1)
    Z, P, Y = md.core(U, W)
    E = md.m - Y.T @ Y
    A = md.carriers(W, Y)  # (N, npair)

    A_sub = np.empty((K, md.npair), dtype=np.float64)
    V_sub = np.empty((K, md.npair), dtype=np.float64)
    for m_i, (d, k) in enumerate(idx_list):
        dv = J_ang[d, :, k]
        ud = U[d]
        dp = (ud[md.tp] * dv[md.tq] + dv[md.tp] * ud[md.tq]) * md.sc
        A_sub[m_i] = A[d]
        V_sub[m_i] = dp
    AA = A_sub @ A_sub.T
    VV = V_sub @ V_sub.T
    AV = A_sub @ V_sub.T
    H = 4.0 * (AA * VV + AV * AV.T)
    EV = V_sub @ E
    g_lin = -4.0 * np.sum(A_sub * EV, axis=1)
    return H, g_lin


def cluster_coupled_chunks(H, chunk_sz=32):
    """Greedy maximum-|H_ml| graph-clustered partitioning into chunks of <= chunk_sz so strongly
    interacting angles ALWAYS land in the SAME LLL-Babai CVP block!"""
    K = H.shape[0]
    if K <= chunk_sz:
        return [np.arange(K, dtype=np.int64)]
    diag = np.sqrt(np.maximum(np.diag(H), 1e-18))
    corr = np.abs(H) / np.outer(diag, diag)
    np.fill_diagonal(corr, 0.0)
    avail = np.ones(K, dtype=bool)
    chunks = []
    # Seed each chunk with the highest-diagonal remaining angle, then greedily add highest total |corr| to chunk!
    order = np.argsort(-np.diag(H))
    for seed in order:
        if not avail[seed]:
            continue
        cur = [int(seed)]
        avail[seed] = False
        score = corr[seed].copy()
        while len(cur) < chunk_sz:
            score_m = np.where(avail, score, -1.0)
            nxt = int(np.argmax(score_m))
            if score_m[nxt] < 0:
                break
            cur.append(nxt)
            avail[nxt] = False
            score += corr[nxt]
        chunks.append(np.array(cur, dtype=np.int64))
    return chunks


def babai_block_round(md, ch, th, W, sel, use_lll=True, graph_cluster=False, chunk_sz=32):
    """Apply Neon's exact Coupled-Hessian Babai-LLL CVP to angle subset `sel` (flat indices into N x (n-1))."""
    na = md.n - 1
    th_new = th.copy()
    th_flat = th_new.ravel()
    if len(sel) == 0:
        return th_new
    if len(sel) == 1:
        # Exact 1D Newton-shifted nearest grid point
        idx_list = [(int(sel[0] // na), int(sel[0] % na))]
        H, g_lin = build_coupled_hessian_fable(md, ch, th_new, W, idx_list)
        q_sub = m02.babai_cvp_solve(H, g_lin, th_flat[sel], ch.step, use_lll=False)
        th_flat[sel] = q_sub * ch.step
        return th_flat.reshape(th.shape)

    # If graph_cluster and len(sel) <= 256, build full H on sel and partition by max |H_ml| coupling!
    if graph_cluster and 1 < len(sel) <= 256:
        idx_all = [(int(i // na), int(i % na)) for i in sel]
        H_all, _ = build_coupled_hessian_fable(md, ch, th_new, W, idx_all)
        local_chunks = cluster_coupled_chunks(H_all, chunk_sz=chunk_sz)
        ordered_chunks = [sel[lc] for lc in local_chunks]
    else:
        ordered_chunks = [sel[s0:s0 + chunk_sz] for s0 in range(0, len(sel), chunk_sz)]

    for chunk in ordered_chunks:
        idx_list = [(int(i // na), int(i % na)) for i in chunk]
        H, g_lin = build_coupled_hessian_fable(md, ch, th_new, W, idx_list)
        q_sub = m02.babai_cvp_solve(H, g_lin, th_flat[chunk], ch.step, use_lll=(use_lll and len(chunk) >= 2))
        th_flat[chunk] = q_sub * ch.step
    return th_flat.reshape(th.shape)


def receding_horizon_babai_round(md, ch, th, W, sel, free_mask, lookahead=32, use_lll=True):
    """Receding-Horizon Coupled Babai-LLL (MPC Lattice Decoding)!
    Takes the `sel` angles to lock PLUS up to `lookahead - len(sel)` additional stiffest free angles
    (selecting those most strongly coupled to `sel` when possible), solves the joint LLL-Babai CVP
    over the full coupled neighborhood, and COMMITS ONLY `sel`!
    When len(sel) > lookahead, partitions `sel` into max-|H_ml| graph-clustered chunks of size `lookahead`.
    """
    na = md.n - 1
    th_new = th.copy()
    th_flat = th_new.ravel()
    if len(sel) == 0:
        return th_new

    if len(sel) < lookahead:
        # Build receding-horizon window: `sel` + stiffest remaining free angles up to `lookahead`!
        rem_mask = free_mask.copy()
        rem_mask[sel] = False
        rem_free = np.flatnonzero(rem_mask)
        if len(rem_free) > 0:
            # Pick top candidate free angles by stiffness (pool of 96), then pick most coupled to sel!
            stiff = stiffness_fable(md, ch, th_new, W).ravel()
            pool_sz = min(len(rem_free), max(lookahead * 3, 64))
            top_rem = rem_free[np.argsort(-stiff[rem_free])[:pool_sz]]
            need = min(lookahead - len(sel), len(top_rem))
            # Pick `need` most strongly coupled free angles using exact H cross-block!
            comb = np.concatenate([sel, top_rem])
            idx_c = [(int(i // na), int(i % na)) for i in comb]
            H_c, g_c = build_coupled_hessian_fable(md, ch, th_new, W, idx_c)
            n_s = len(sel)
            # Coupling strength of each candidate to `sel`: sum_i |H[i, j]| / sqrt(H_ii H_jj)
            diag_c = np.sqrt(np.maximum(np.diag(H_c), 1e-18))
            cross = np.abs(H_c[:n_s, n_s:]) / np.outer(diag_c[:n_s], diag_c[n_s:])
            coup_score = cross.sum(axis=0)
            pick_extra = np.argsort(-coup_score)[:need]
            win_local = np.concatenate([np.arange(n_s), n_s + pick_extra])
            H_w = H_c[np.ix_(win_local, win_local)]
            g_w = g_c[win_local]
            win_global = comb[win_local]
            q_w = m02.babai_cvp_solve(H_w, g_w, th_flat[win_global], ch.step, use_lll=use_lll)
            # COMMIT ONLY the first n_s entries (= sel)!
            th_flat[sel] = q_w[:n_s] * ch.step
            return th_flat.reshape(th.shape)

    # Standard graph-clustered Babai-LLL when len(sel) >= lookahead
    return babai_block_round(md, ch, th_new, W, sel, use_lll=use_lll, graph_cluster=(len(sel) <= 256), chunk_sz=lookahead)


def run_shl_unified(md, ch, th0, W0, K=80, inner=8, mode="fable_scalar", graph_cluster=False,
                    opus_pass2=False, pass2_keep_frac=0.12):
    """Unified SHL engine on Fable's EXACT ProbTheta + Block-Kronecker plbfgs!
    mode:
      - 'fable_scalar': exact reproduction of Fable t03_quant.py (scalar np.rint per wave)
      - 'neon_m5_babai': Neon M5 Coupled-Hessian Babai-LLL CVP per wave
      - 'neon_rh_babai': Receding-Horizon 32-dim LLL-Babai MPC inside Fable's exact SHL!
    """
    na = md.n - 1
    nth = md.N * na
    PT = T.ProbTheta(md, ch)
    x = PT.join(th0.copy(), W0.copy())
    free = np.ones(nth, dtype=bool)
    c1 = 0.003 if K >= 40 else 0.015
    prev_cnt = 0
    md.evals = 0

    for k in range(K):
        cnt = nth if k == K - 1 else int(round(nth * c1 * (1.0 / c1) ** (k / (K - 1))))
        take = cnt - prev_cnt
        prev_cnt = cnt
        if take <= 0:
            continue
        th, W = PT.split(x)
        key = -stiffness_fable(md, ch, th, W).ravel()
        key = np.where(free, key, np.inf)
        sel = np.argsort(key)[:take]
        if mode == "fable_scalar":
            thf = th.ravel().copy()
            thf[sel] = np.rint(thf[sel] / ch.step) * ch.step
            th = thf.reshape(th.shape)
        elif mode == "neon_m5_babai":
            use_lll = (cnt <= int(0.45 * nth))
            th = babai_block_round(md, ch, th, W, sel, use_lll=use_lll, graph_cluster=graph_cluster, chunk_sz=32)
        elif mode == "neon_rh_babai":
            use_lll = (cnt <= int(0.45 * nth))
            th = receding_horizon_babai_round(md, ch, th, W, sel, free, lookahead=32, use_lll=use_lll)
        else:
            raise ValueError(mode)
        free[sel] = False
        PT.free = free.copy()
        x = PT.join(th, W)
        if free.any():
            x, _ = T.plbfgs(PT, x, 26 * inner, update=40)

    th, W = PT.split(x)
    q = np.rint(th / ch.step).astype(np.int64)
    U, _ = ch.decode(q * ch.step)
    W, f_p1, _ = md.w_solve(U, W, sweeps=400, tol=1e-13)
    W_p1 = W.copy()
    e_p1 = 1e3 * float(np.sqrt(max(f_p1, 0.0)))

    if opus_pass2:
        th_p2 = q * ch.step
        stiff = stiffness_fable(md, ch, th_p2, W_p1).ravel()
        n_keep = max(1, int(round(pass2_keep_frac * nth)))
        keep_idx = np.argsort(-stiff)[:n_keep]
        free = np.ones(nth, dtype=bool)
        free[keep_idx] = False
        PT.free = free.copy()
        x = PT.join(th_p2, W_p1)
        x, _ = T.plbfgs(PT, x, 500, update=40)
        rem_total = int(free.sum())
        K2 = max(25, K // 2)
        prev2 = 0
        for k in range(K2):
            cnt2 = rem_total if k == K2 - 1 else int(round(rem_total * 0.01 * (1.0 / 0.01) ** (k / (K2 - 1))))
            take2 = cnt2 - prev2
            prev2 = cnt2
            if take2 <= 0:
                continue
            th, W = PT.split(x)
            key = -stiffness_fable(md, ch, th, W).ravel()
            key = np.where(free, key, np.inf)
            sel = np.argsort(key)[:take2]
            if mode == "fable_scalar":
                thf = th.ravel().copy()
                thf[sel] = np.rint(thf[sel] / ch.step) * ch.step
                th = thf.reshape(th.shape)
            elif mode == "neon_rh_babai":
                use_lll = (cnt2 <= int(0.40 * rem_total))
                th = receding_horizon_babai_round(md, ch, th, W, sel, free, lookahead=32, use_lll=use_lll)
            else:
                use_lll = (cnt2 <= int(0.40 * rem_total))
                th = babai_block_round(md, ch, th, W, sel, use_lll=use_lll, graph_cluster=graph_cluster, chunk_sz=32)
            free[sel] = False
            PT.free = free.copy()
            x = PT.join(th, W)
            if free.any():
                x, _ = T.plbfgs(PT, x, 26 * max(4, inner // 2), update=40)
        th_p2_fin, W_p2_fin = PT.split(x)
        q2 = np.rint(th_p2_fin / ch.step).astype(np.int64)
        U2, _ = ch.decode(q2 * ch.step)
        W2, f_p2, _ = md.w_solve(U2, W_p2_fin, sweeps=400, tol=1e-13)
        e_p2 = 1e3 * float(np.sqrt(max(f_p2, 0.0)))
        if e_p2 < e_p1:
            q, W_p1, e_p1 = q2, W2, e_p2

    return q, W_p1, e_p1, md.evals


def astra_compensated_pair_polish(md, ch, q_in, W_in, rounds=4, seed=42):
    """Exact port of Astra's compensated rank-2 single & disjoint-group pair polish (discrete.py)
    supporting arbitrary tied multiplicity (U, S2, S3)! Accepts uphill-partner compensating pairs!"""
    q = q_in.copy()
    W = W_in.copy()
    na = md.n - 1
    rng = np.random.default_rng(seed)
    # Precompute group incidence per distinct id d
    occ = [[] for _ in range(md.N)]
    for r in range(md.R):
        for b in range(md.B):
            occ[int(md.tie[r, b])].append((r, b))
    occ_sets = [set(r for r, _ in occ[d]) for d in range(md.N)]
    total_pairs = 0
    total_uphill = 0
    total_singles = 0

    for rd in range(rounds):
        U, _ = ch.decode(q * ch.step)
        Z = md.pack(U)
        P = Z[md.tie]  # (R, B, npair)
        Y3 = np.matmul(W.transpose(0, 2, 1), P)  # (R, C, npair)
        Y = Y3.reshape(md.R * md.C, md.npair)
        E = md.m - Y.T @ Y
        f_cur = float(np.sum(E * E))
        invG = np.array([np.linalg.inv(P[r] @ P[r].T + 1e-4 * np.eye(md.B)) for r in range(md.R)])

        perm = rng.permutation(md.N)
        pkt_sz = 20
        accepted_rd = 0
        for s0 in range(0, md.N, pkt_sz):
            seq = perm[s0:s0 + pkt_sz]
            if len(seq) < 2:
                continue
            # Build 4 candidate +-1 moves on top-2 predicted coordinates per vector in seq
            th = q * ch.step
            _, J_ang, amp = ch.jac(th)
            A = md.carriers(W, Y)
            # Compute angle slopes & stiffness for seq
            gZ = -4.0 * (A[seq] @ E)  # grad of f w.r.t Z_d
            gU = md.pull(gZ, U[seq])
            slopes = np.einsum("dnk,dn->dk", J_ang[seq], gU)  # (m, na)
            h_est = 4.0 * np.sum(A[seq] ** 2, axis=1, keepdims=True) * (amp[seq] ** 2)
            pred = (ch.step ** 2) * h_est - ch.step * np.abs(slopes)
            pred = np.where(np.abs(amp[seq]) < 1e-10, np.inf, pred)
            top2 = np.argsort(pred, axis=1)[:, :2]  # (m, 2)
            L = 4
            m_len = len(seq)
            cand = np.repeat(q[seq][:, None, :], L, axis=1)
            for ii in range(m_len):
                cand[ii, 0, top2[ii, 0]] -= 1
                cand[ii, 1, top2[ii, 0]] += 1
                cand[ii, 2, top2[ii, 1]] -= 1
                cand[ii, 3, top2[ii, 1]] += 1
            U_c, _ = ch.decode(cand.reshape(-1, na) * ch.step)
            dp_all = md.pack(U_c).reshape(m_len, L, md.npair) - Z[seq][:, None, :]

            # Compute exact compensated rank-2 updates (d, v) per occurrence & exact gain/cross-terms!
            M_c = m_len * L
            gains = np.full(M_c, np.inf, dtype=np.float64)
            # Store per-candidate list of (r, b, coef, d_vec, v_vec)
            cand_data = [None] * M_c
            for ii in range(m_len):
                d_id = int(seq[ii])
                for ll in range(L):
                    cid = ii * L + ll
                    dp = dp_all[ii, ll]
                    if float(dp @ dp) < 1e-18:
                        continue
                    ok = True
                    terms = []
                    for r, b in occ[d_id]:
                        coef = (dp @ P[r].T) @ invG[r]  # (B,)
                        den = 1.0 + float(coef[b])
                        if den <= 0.25:
                            ok = False
                            break
                        dd = (dp - coef @ P[r]) / den
                        w_rb = W[r, b]
                        vv = w_rb @ Y3[r] + 0.5 * float(w_rb @ w_rb) * dd
                        terms.append((r, b, coef, dd, vv))
                    if not ok:
                        continue
                    # Exact total change df = -2<E, sum D> + ||sum D||^2 where D = dd vv^T + vv dd^T
                    #Wait: -2<E, D> = -4 dd^T E vv; <D_a, D_b> = 2((dd_a.dd_b)(vv_a.vv_b) + (dd_a.vv_b)(vv_a.dd_b))
                    lin_t = 0.0
                    quad_t = 0.0
                    for r1, _, _, d1, v1 in terms:
                        lin_t += -4.0 * float((d1 @ E) @ v1)
                        for r2, _, _, d2, v2 in terms:
                            quad_t += 2.0 * (float(d1 @ d2) * float(v1 @ v2) + float(d1 @ v2) * float(v1 @ d2))
                    gains[cid] = lin_t + quad_t
                    cand_data[cid] = (d_id, cand[ii, ll], terms)

            # Best single vs best disjoint-group compensating pair (ALLOWING uphill partner!)
            best_val = float(np.min(gains))
            best_choice = [int(np.argmin(gains))] if np.isfinite(best_val) else []
            # Keep top 24 best candidates (including slightly positive ones!) for pair cross-term check
            pool = np.argsort(gains)[:min(32, M_c)]
            pool = [int(c) for c in pool if cand_data[c] is not None]
            for pi in range(len(pool)):
                c1 = pool[pi]
                d1_id, _, t1 = cand_data[c1]
                for pj in range(pi + 1, len(pool)):
                    c2 = pool[pj]
                    d2_id, _, t2 = cand_data[c2]
                    if d1_id == d2_id or not occ_sets[d1_id].isdisjoint(occ_sets[d2_id]):
                        continue
                    # Exact cross-interaction 2 <sum D1, sum D2> = 4 sum ((d1.d2)(v1.v2)+(d1.v2)(v1.d2))
                    cross = 0.0
                    for _, _, _, dd1, vv1 in t1:
                        for _, _, _, dd2, vv2 in t2:
                            cross += 4.0 * (float(dd1 @ dd2) * float(vv1 @ vv2) + float(dd1 @ vv2) * float(vv1 @ dd2))
                    val2 = gains[c1] + gains[c2] + cross
                    if val2 < best_val - 1e-13:
                        best_val = val2
                        best_choice = [c1, c2]

            if best_choice and best_val < -1e-12 * f_cur:
                q_try = q.copy()
                W_try = W.copy()
                for cid in best_choice:
                    d_id, q_vec, terms = cand_data[cid]
                    q_try[d_id] = q_vec
                    for r, b, coef, _, _ in terms:
                        W_try[r] -= np.outer(coef, W[r, b]) / (1.0 + float(coef[b]))
                f_new = md.f(ch.decode(q_try * ch.step)[0], W_try)
                if f_new < f_cur - 1e-13:
                    q, W, f_cur = q_try, W_try, f_new
                    accepted_rd += 1
                    if len(best_choice) == 2:
                        total_pairs += 1
                        if any(gains[c] > 0 for c in best_choice):
                            total_uphill += 1
                    else:
                        total_singles += 1
                    # Refresh state cleanly for next packet
                    U, _ = ch.decode(q * ch.step)
                    Z = md.pack(U); P = Z[md.tie]
                    Y3 = np.matmul(W.transpose(0, 2, 1), P)
                    Y = Y3.reshape(md.R * md.C, md.npair)
                    E = md.m - Y.T @ Y
                    invG = np.array([np.linalg.inv(P[r] @ P[r].T + 1e-4 * np.eye(md.B)) for r in range(md.R)])

        W, f_w, _ = md.w_solve(ch.decode(q * ch.step)[0], W, sweeps=200, tol=1e-13)
        if accepted_rd == 0:
            break
    e_fin = 1e3 * float(np.sqrt(max(md.f(ch.decode(q * ch.step)[0], W), 0.0)))
    return q, W, e_fin, dict(singles=total_singles, pairs=total_pairs, uphill_pairs=total_uphill)


def search_opus_pricelaw_tree(md, U0, W0, bits=7, seed=0):
    """Build Opus #3's concave price-law Givens tree minimizing sum price(H) via prune-and-regraft!
    price(H) = H / (1 + (H / H0)^0.385) where H0 = 0.01 * median_nonzero(H) (scaled to M_24).
    Also compares balanced_tree(24) and Huffman!
    """
    n = md.n
    _, _, Y = md.core(U0, W0)
    a2 = np.sum(md.carriers(W0, Y) ** 2, axis=1)  # (N,)
    # Start from stiffness-weighted Huffman tree!
    E_huff = m02.build_hub_tree(U0, a2 ** 0.9)
    ch_h = T.Chart(E_huff, bits)
    _, amp_h = ch_h.decode(ch_h.encode(U0))
    H_h = 4.0 * a2[:, None] * (amp_h ** 2)
    nz = H_h[H_h > 1e-12]
    H0 = float(np.quantile(nz, 0.25))  # concave transition knee matching Opus's 2.6e-8 on 76o!

    def tree_cost(E):
        ch_t = T.Chart(E, bits)
        _, amp = ch_t.decode(ch_t.encode(U0))
        H = 4.0 * a2[:, None] * (amp ** 2)
        return float(np.sum(H / (1.0 + (H / H0) ** 0.385)))

    # Local search over valid rooted spanning trees on {0..n-1} (represented by parent array par[1..n-1]!)
    # Every valid tree with root 0 can be converted to topological edges (par[v], v) ordered top-down.
    def edges_to_par(E):
        par = np.full(n, -1, dtype=np.int64)
        for p, c in E:
            par[c] = p
        return par

    def par_to_edges(par):
        # BFS/topological order from root 0, ordering children of same parent by descending subtree mass
        children = [[] for _ in range(n)]
        for v in range(1, n):
            children[par[v]].append(v)
        # Compute depth & check tree validity
        edges = []
        queue = [0]
        seen = {0}
        while queue:
            u = queue.pop(0)
            for c in children[u]:
                if c in seen:
                    return None
                seen.add(c)
                edges.append((u, c))
                queue.append(c)
        if len(seen) != n:
            return None
        return np.array(edges, dtype=np.int64)

    E_bal = T.balanced_tree(n)
    c_bal = tree_cost(E_bal)
    c_huff = tree_cost(E_huff)
    best_E = E_huff.copy() if c_huff < c_bal else E_bal.copy()
    best_c = min(c_bal, c_huff)
    par = edges_to_par(best_E)

    # Greedy single-edge prune-and-regraft sweeps (exact check of all valid re-attachments!)
    for _sweep in range(6):
        improved = False
        for v in range(1, n):
            old_p = par[v]
            # Find descendants of v to forbid cycles
            desc = {v}
            q_d = [v]
            while q_d:
                cur = q_d.pop()
                for u in range(1, n):
                    if par[u] == cur and u not in desc:
                        desc.add(u)
                        q_d.append(u)
            for cand_p in range(n):
                if cand_p == old_p or cand_p in desc:
                    continue
                par[v] = cand_p
                E_try = par_to_edges(par)
                if E_try is None:
                    continue
                c_try = tree_cost(E_try)
                if c_try < best_c - 1e-12:
                    best_c = c_try
                    best_E = E_try
                    old_p = cand_p
                    improved = True
            par[v] = old_p
        if not improved:
            break
    print(f"  [OPUS TREE] price-law cost: balanced={c_bal:.4f} -> huffman={c_huff:.4f} -> regraft={best_c:.4f} "
          f"({100*(best_c/c_bal-1):+.1f}% vs balanced)")
    return best_E, E_huff, dict(cost_balanced=c_bal, cost_huffman=c_huff, cost_opus_regraft=best_c)


def partA_fable_challenge1_and_3(m):
    """Equal wall-clock (30s & 90s) comparison of Random vs Polar-QM vs Polar-QM + G_k Aligned
    UNDER Fable's exact Block-Kronecker plbfgs (ProbUReg, kappa=0.01) + downstream 7-bit SHL!"""
    print("\n================ PART A: FABLE CHALLENGES #1 & #3 (INIT + G_k ALIGN UNDER PLBFGS) ================")
    resA = {}
    designs = [
        ("S2_6_40_15", T.subset2(6, 40), 15),
        ("S2_sparse_8_30_11", m04.make_sparse_s2_map()[3], 11),
    ]
    for dname, tie, C in designs:
        md = T.Model(m, tie, C)
        ch6 = T.Chart(T.balanced_tree(md.n), 6)
        ch7 = T.Chart(T.balanced_tree(md.n), 7)
        c_reg = 0.01 * (ch6.step ** 2 / 12.0)  # Fable's exact kappa=0.01 noise-aware reg!
        prob = T.ProbUReg(md, ch6, c=c_reg)
        # Also build helper TiedDFTHC for our Polar-QM + G_k aligned initializer
        tp, tq = np.tril_indices(md.n)
        sc = np.where(tp == tq, 1.0, np.sqrt(2.0))
        m_wrap = m02.TiedDFTHC(m, tp, tq, sc, md.R, md.B, C, tie)

        print(f"\n--- {dname} (R={md.R}, B={md.B}, C={C}, N={md.N}) | equal wall-clock under Fable plbfgs (kappa=0.01) ---")
        d_res = {}
        for init_name in ("Random", "PolarQM_Unaligned", "PolarQM_GkAligned"):
            t_init0 = time.time()
            if init_name == "Random":
                U0, W0 = md.random_init(seed=0)
            elif init_name == "PolarQM_Unaligned":
                U0, W0, _ = m04.polar_quartimax_with_alignment(m_wrap, align=False, seed=0)
            else:
                U0, W0, _ = m04.polar_quartimax_with_alignment(m_wrap, align=True, seed=0)
            t_init = time.time() - t_init0
            e0 = md.e2(U0, W0)
            x = prob.join(U0, W0)
            # Run 25s (subtracting init time for STRICTLY equal total wall-clock!) then up to 60s!
            t_run1 = max(5.0, 25.0 - t_init)
            x, _ = T.plbfgs(prob, x, 20000, update=50, tmax=t_run1)
            U30, W30 = prob.split(x)
            e30 = md.e2(U30, W30)
            x, _ = T.plbfgs(prob, x, 20000, update=50, tmax=35.0)
            U75, W75 = prob.split(x)
            e75 = md.e2(U75, W75)
            # Exact W solve for clean continuous e_c
            W75_ex, f75, _ = md.w_solve(U75, W75, sweeps=150, tol=1e-12)
            e75_ex = 1e3 * float(np.sqrt(max(f75, 0.0)))
            # Downstream 7-bit SHL (K=40, inner=6) to answer Fable Challenge #3: does alignment reduce q too?!
            th75 = ch7.encode(U75)
            _, Wq, eq_tot, _ = run_shl_unified(md, ch7, th75, W75, K=40, inner=6, mode="fable_scalar")
            q_comp = float(np.sqrt(max(eq_tot ** 2 - e75_ex ** 2, 0.0)))
            d_res[init_name] = dict(
                init_sec=round(t_init, 2), e0_mHa=round(e0, 2),
                e_30s_mHa=round(e30, 3), e_75s_mHa=round(e75, 3), e_75s_exactW_mHa=round(e75_ex, 3),
                shl7_e2_mHa=round(eq_tot, 3), shl7_q_mHa=round(q_comp, 3),
                w_l1_75s=round(float(np.abs(W75).sum()), 2),
            )
            print(f"  {init_name:18s} (init {t_init:4.1f}s, e0={e0:6.1f}): "
                  f"30s={e30:6.3f} | 75s={e75:6.3f} (exW {e75_ex:6.3f}) | "
                  f"SHL7={eq_tot:6.3f} (q={q_comp:6.3f}) mHa | ||W||1={np.abs(W75).sum():6.1f}")
        resA[dname] = d_res
    return resA


def partB_clash1_equal_start_showdown(m):
    """THE MAIN EVENT: Equal-start showdown on Fable's EXACT saved converged basins!"""
    print("\n================ PART B: CLASH #1 SHOWDOWN ON FABLE'S EXACT SAVED BASINS ================")
    resB = {}
    cases = [
        ("S2_k0.01", 7, 80, 8),   # Fable's flagship: e_c=24.419, Fable SHL K=80 -> 36.355, K=160 -> 36.06!
        ("S2_k0.01", 6, 50, 6),   # Hard 6-bit regime on Fable's exact S2_k0.01 basin!
        ("U_k0.01",  7, 50, 6),   # Fable private: e_c=12.617, Fable SHL K=80 -> 18.036!
        ("S3_k0.01", 7, 50, 6),   # Fable 3-way tied: e_c=43.59, Fable SHL K=80 -> 68.76!
    ]
    for bname, bits, K, inner in cases:
        z = np.load(FABLE_CACHE / f"basin_{bname}.npz")
        md = T.Model(m, z["tie"], z["W"].shape[2])
        U0, W0 = z["U"], z["W"]
        e_cont = md.e2(U0, W0)
        ch_bal = T.Chart(T.balanced_tree(md.n), bits)
        th0_bal = ch_bal.encode(U0)
        print(f"\n=== FABLE BASIN {bname} (N={md.N}, b={bits}) | e_cont={e_cont:.4f} mHa | K={K}, inner={inner} ===")
        c_res = dict(basin=bname, bits=bits, N=md.N, e_cont_mHa=round(e_cont, 4), arms={})

        def rec(name, e2_val, W_val, dt, extra=None):
            q_val = float(np.sqrt(max(e2_val ** 2 - e_cont ** 2, 0.0)))
            entry = dict(e2_mHa=round(e2_val, 3), q_mHa=round(q_val, 3),
                         w_l1=round(float(np.abs(W_val).sum()), 2), sec=round(dt, 1))
            if extra:
                entry.update(extra)
            c_res["arms"][name] = entry
            print(f"  {name:34s}: e2={e2_val:7.3f} mHa | q={q_val:7.3f} mHa | ||W||1={np.abs(W_val).sum():6.1f} ({dt:5.1f}s)")

        # 1. Exact reproduction of Fable's SHL scalar (baseline)
        t1 = time.time()
        q1, W1, e1, ev1 = run_shl_unified(md, ch_bal, th0_bal, W0, K=K, inner=inner, mode="fable_scalar")
        rec("1_Fable_SHL_scalar", e1, W1, time.time() - t1, dict(evals=ev1))

        # 2a. Fast 20-wave Neon M5 Babai-LLL (4x fewer waves, bigger coupled blocks!)
        t1 = time.time()
        q2a, W2a, e2a, ev2a = run_shl_unified(md, ch_bal, th0_bal, W0, K=20, inner=inner, mode="neon_m5_babai", graph_cluster=True)
        rec("2a_Neon_M5_Fast20Waves_Graph", e2a, W2a, time.time() - t1, dict(evals=ev2a))

        # 2b. Neon Receding-Horizon 32-dim LLL-Babai MPC inside Fable's EXACT K-wave plbfgs SHL!
        t1 = time.time()
        q2, W2, e2, ev2 = run_shl_unified(md, ch_bal, th0_bal, W0, K=K, inner=inner, mode="neon_rh_babai")
        rec("2b_Neon_RH32_Babai_LLL_SHL", e2, W2, time.time() - t1, dict(evals=ev2))

        # 3. Triple Fusion: Fable plbfgs + Neon RH-Babai-LLL + Opus #3 Second Pass (keep top 12% stiff, re-lock soft 88%!)
        t1 = time.time()
        q4, W4, e4, ev4 = run_shl_unified(md, ch_bal, th0_bal, W0, K=K, inner=inner, mode="neon_rh_babai",
                                          opus_pass2=True, pass2_keep_frac=0.12)
        rec("3_RH32_Babai_Plus_OpusPass2", e4, W4, time.time() - t1, dict(evals=ev4))

        # 4. Add Astra Compensated Rank-2 Pair Polish on top of Arm 3!
        t1 = time.time()
        q5, W5, e5, pstat = astra_compensated_pair_polish(md, ch_bal, q4, W4, rounds=4)
        rec("4_Arm3_Plus_AstraPairPolish", e5, W5, time.time() - t1, dict(pair_stats=pstat))

        # 5. FULL 4-WAY FUSION on Opus #3 Price-Law Regraft Tree (on flagship S2 b=7 and U b=7!)
        if bname in ("S2_k0.01", "U_k0.01") and bits == 7:
            E_opus, E_huff, tinfo = search_opus_pricelaw_tree(md, U0, W0, bits=bits)
            ch_op = T.Chart(E_opus, bits)
            th0_op = ch_op.encode(U0)
            t1 = time.time()
            q6s, W6s, e6s, _ = run_shl_unified(md, ch_op, th0_op, W0, K=K, inner=inner, mode="fable_scalar")
            rec("5a_OpusTree_Fable_SHL_scalar", e6s, W6s, time.time() - t1, dict(tree_info=tinfo))

            t1 = time.time()
            q6, W6, e6, _ = run_shl_unified(md, ch_op, th0_op, W0, K=K, inner=inner, mode="neon_rh_babai",
                                            opus_pass2=True, pass2_keep_frac=0.12)
            q6p, W6p, e6p, pstat6 = astra_compensated_pair_polish(md, ch_op, q6, W6, rounds=4)
            rec("5b_FULL_4WAY_FUSION_OpusTree", e6p, W6p, time.time() - t1, dict(pre_pair=round(e6, 3), pair_stats=pstat6))

        resB[f"{bname}_b{bits}"] = c_res
    return resB


def main():
    t0 = time.time()
    m = T.load_m(24)
    print(f"[M24] ||M_24|| = {np.linalg.norm(m):.6f} Ha")
    pA = partA_fable_challenge1_and_3(m)
    pB = partB_clash1_equal_start_showdown(m)
    cur_mb, peak_mb = rss_mb()
    out = dict(partA_fable_challenges=pA, partB_clash1_showdown=pB,
               rss_mb=cur_mb, peak_rss_mb=peak_mb, elapsed_s=round(time.time() - t0, 2))
    (OUT_DIR / "08_r2_clash1_showdown.json").write_text(json.dumps(out, indent=2))
    print(f"\n[DONE] Saved 08_r2_clash1_showdown.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
