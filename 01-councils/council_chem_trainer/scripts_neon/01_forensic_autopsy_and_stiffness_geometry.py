"""Council #4 Round 1 (Neon) — Script 01:
Forensic Autopsy of #48 / Wave-12 Quantization Wall + Real 76-Orbital Stiffness Geometry
+ Schur-Complement (W-Absorbed) vs Raw Stiffness + Carry-Boundary Cliff Audit
+ FP32 Cancellation Floor vs FP64-Anchored Residual Audit.

CPU-only, <= 250 MB RAM, single BLAS thread.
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

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra import dfthc_math as dm

OUT_DIR = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem_trainer\scripts_neon")
L500_CACHE = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\femoco_L500_cache.npz")
W12_ZIP = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_wave12_allgreen_b7_sub220m\release\best.zip")
N = 76
UNIT = np.pi / 64.0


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


def incoming_amplitudes(words, edges, brot=7):
    theta = np.pi * words / float(1 << (brot - 1))
    nv, na = theta.shape
    vec = np.zeros((nv, na + 1), dtype=np.float64)
    vec[:, 0] = 1.0
    amp = np.zeros((nv, na), dtype=np.float64)
    for k, (p, c) in enumerate(edges):
        pv = vec[:, p].copy()
        cv = vec[:, c].copy()
        amp[:, k] = np.abs(pv)
        co, si = np.cos(theta[:, k]), np.sin(theta[:, k])
        vec[:, p] = co * pv - si * cv
        vec[:, c] = si * pv + co * cv
    return amp, vec


def main():
    t0 = time.time()
    with zipfile.ZipFile(W12_ZIP) as zf:
        with zf.open("submission.npz") as f:
            z = np.load(io.BytesIO(f.read()))
            sub = {k: z[k].copy() for k in z.files}
    l500 = {k: v for k, v in np.load(L500_CACHE).items()}

    words = sub["angle_words"].astype(np.int64)  # (1727, 75)
    edges = sub["tree_edges"].astype(np.int64)
    W = sub["W"].astype(np.float64)              # (13, 127, 32)
    R, B, C = W.shape
    amp, u_all = incoming_amplitudes(words, edges, 7)
    u_ob = u_all[:N]
    u_tb = u_all[N:].reshape(R, B, N)

    # 1. Raw vs Schur-complement (W-absorbed) stiffness per two-body vector
    # Raw: s2_raw[r,b] = 4 * ||a_{r,b}||_F^2 where a_{r,b} = sum_c W[r,b,c] X[r,c]
    # Note: for a tangent dv on u_{r,b}, dp = u dv^T + dv u^T.
    # Its projection onto group r's projector span Z_r = {p(u_{r,j})} is absorbed by W_r!
    # Exact Schur-complement factor per row b in group r:
    # Let G_r = (U_r U_r^T)^2 (B x B), P_perp = I - Z_r^T G_r^{-1} Z_r.
    # The exact orthogonal tangent stiffness for a tangent direction v (v perp u_b) is:
    # 4 ||a_b||^2 ||v||^2 - 4 ||a_b||^2 * <dp, P_span dp> / 2  (approx via diagonal Schur).
    # Even more exact: compute for EVERY (r,b) the 76x76 tangent metric before and after W-projection!
    tp, tq = np.tril_indices(N)
    sc = np.where(tp == tq, 1.0, np.sqrt(2.0))

    raw_mu = np.zeros((R, B), dtype=np.float64)
    schur_ratio_iso = np.zeros((R, B), dtype=np.float64)
    schur_ratio_tree = np.zeros((R, B), dtype=np.float64)
    tree_action = np.zeros((R, B), dtype=np.float64)
    h_raw = np.zeros((R, B, N - 1), dtype=np.float64)
    h_schur = np.zeros((R, B, N - 1), dtype=np.float64)

    # Compute exact depth of each leaf orbital
    depth = np.zeros(N, dtype=np.int64)
    for p, c in edges:
        depth[c] = depth[p] + 1

    # Also compute exact tangent vectors dv_{b,k} for every edge k in one group (check ratio)
    for r in range(R):
        Ur = u_tb[r]  # (B, N)
        Zr = (Ur[:, tp] * Ur[:, tq]) * sc[None, :]  # (B, 2926)
        Yr = W[r].T @ Zr  # (C, 2926)
        Ar = W[r] @ Yr    # (B, 2926)
        mu_r = np.sum(Ar * Ar, axis=1)  # ||a_b||^2
        raw_mu[r] = mu_r
        Gr = Zr @ Zr.T
        Gr_inv = np.linalg.inv(Gr + 1e-10 * np.eye(B))
        # For a random unit tangent v perp u_b:
        # E_v[ ||P_perp(u_b v^T + v u_b^T)||_F^2 ] / E_v[ ||u_b v^T + v u_b^T||_F^2 ]
        # Wait: ||u_b v^T + v u_b^T||_F^2 = 2 ||v||^2.
        # <Z_j, u_b v^T + v u_b^T> = 2 (u_b . u_j) (v . u_j).
        # Let C_b = sum_{j,l} (G_r^{-1})_{jl} (u_b . u_j)(u_b . u_l) u_j u_l^T  (N x N)!
        # Then ||P_span(dp)||_F^2 = 4 v^T C_b v, while ||dp||_F^2 = 2 ||v||^2!
        # So ||P_perp(dp)||_F^2 = 2 v^T (I - 2 C_b) v!!
        # EXACT CLOSED-FORM SCHUR TANGENT METRIC ON S^{75}: M_b = I - 2 P_{u_b^perp} C_b P_{u_b^perp}!
        S_r = Ur @ Ur.T  # (B, B)
        # Note: C_b = U_r^T (diag(S_r[b]) G_r^{-1} diag(S_r[b])) U_r
        # Trace of C_b on u_b^perp: sum_{j,l} G_inv[j,l] S[b,j] S[b,l] (S[j,l] - S[b,j] S[b,l])
        # Wait: let's compute exact tangent absorption for every edge k in group r!
        # Tangent for edge k: construct actual unit tangents for all 75 edges via reverse pass?
        # Even simpler: compute trace(P_{u_b^perp} (I - 2 C_b)) / (N-1) AND exact edge projection for r < 3!
        for b in range(B):
            sb = S_r[b]
            # Wait: M_j = Gr_inv * (sb[:,None] * sb[None,:])
            # Tr(P_perp C_b) = sum_{j,l} Gr_inv[j,l] sb[j] sb[l] (S_r[j,l] - sb[j]*sb[l])
            # = sum(Gr_inv * (sb[:,None]*sb[None,:]) * (S_r - sb[:,None]*sb[None,:]))
            outer_s = np.outer(sb, sb)
            tr_c = float(np.sum(Gr_inv * outer_s * (S_r - outer_s)))
            # Since E_v[2 ||v||^2] = 2 and E_v[4 v^T C_b v] = 4 * tr_c / (N - 1):
            frac_absorbed = (2.0 * tr_c) / (N - 1)
            schur_ratio_iso[r, b] = max(0.0, 1.0 - frac_absorbed)
            tree_action[r, b] = float(np.sum(Ur[b] ** 2 * depth))
            h_raw[r, b] = 4.0 * mu_r[b] * (amp[N + r * B + b] ** 2)
            # Exact edge-level Schur for ALL groups (fast: 13*127*75*76 ops ~ 0.8s!)
            C_b = (Ur.T * sb[None, :]) @ Gr_inv @ (Ur * sb[:, None])
            th = words[N + r * B + b] * UNIT
            co, si = np.cos(th), np.sin(th)
            T_k = np.zeros((N - 1, N), dtype=np.float64)
            for k, (p, c) in enumerate(edges):
                T_k[k, p] = -si[k]
                T_k[k, c] = co[k]
            for j, (p, c) in enumerate(edges):
                if j == 0:
                    continue
                pv = T_k[:j, p].copy()
                cv = T_k[:j, c].copy()
                T_k[:j, p] = co[j] * pv - si[j] * cv
                T_k[:j, c] = si[j] * pv + co[j] * cv
            if r == 0 and b == 0:
                err_orth = float(np.max(np.abs(T_k @ T_k.T - np.eye(N - 1))))
                err_u = float(np.max(np.abs(T_k @ Ur[b])))
                print(f"[CHECK] Exact Givens tangent orthonormality err={err_orth:.2e}, perp_u={err_u:.2e}")
            quad_k = np.einsum("ki,ij,kj->k", T_k, C_b, T_k)
            schur_fac_k = np.clip(1.0 - 2.0 * quad_k, 0.0, 1.0)
            h_schur[r, b] = h_raw[r, b] * schur_fac_k
            if np.sum(h_raw[r, b]) > 1e-18:
                schur_ratio_tree[r, b] = float(np.sum(h_schur[r, b]) / np.sum(h_raw[r, b]))

    # Check raw vs Schur predicted naive 7-bit rounding RMS across ALL 13 groups!
    var_raw_7 = (UNIT ** 2 / 12.0) * float(np.sum(h_raw))
    var_schur_7_all = (UNIT ** 2 / 12.0) * float(np.sum(h_schur))
    schur_wt = float(np.sum(h_schur) / np.sum(h_raw))
    print(f"[STIFFNESS] Raw naive-7b RMS = {1e3*np.sqrt(var_raw_7):.2f} mHa | "
          f"EXACT All-13-Group Schur-W RMS = {1e3*np.sqrt(var_schur_7_all):.2f} mHa")
    print(f"[SCHUR RATIO] Mean (1 - W_absorb) iso={schur_ratio_iso.mean():.4f}, "
          f"exact tree all={schur_ratio_tree.mean():.4f}, "
          f"stiffness-weighted all={schur_wt:.4f}")

    # 2. Stiffness concentration per Givens column! (CRITICAL for Piggyback Projection!)
    # Flatten to (R*B, 75)
    H_flat = h_raw.reshape(R * B, N - 1)
    # Also compute exact one-body stiffness so we know how many rows per column carry 90%, 95%, 99%, 99.5% of column stiffness!
    col_quantiles = {}
    for d_piv in (64, 96, 128, 144, 160, 180, 200, 256):
        # If top d_piv stiffest two-body rows per column are interpolated with 0 error,
        # what fraction of total stiffness remains on the soft tail?
        tail_sum = 0.0
        tot_sum = float(np.sum(H_flat))
        for k in range(N - 1):
            col = np.sort(H_flat[:, k])[::-1]
            tail_sum += float(np.sum(col[d_piv:]))
        # Compute predicted RMS noise if bit 0, bit 0..1, or bit 0..2 are randomized ONLY on the tail rows!
        # Randomizing bottom b_rand bits (uniform over 2^b_rand values) has variance:
        # Var(q_rand - q_true) for uniform random over {0..2^b-1}:
        # E[(X - Y)^2] = Var(X) + Var(Y) = 2 * ((2^{2b}-1)/12) * Delta^2  (for bit 0 only: 0.5 * Delta^2;
        # wait: for exact bit flip with prob 0.5 on bit m: E[(2^m Delta * B)^2] = 0.5 * (2^m Delta)^2!)
        # Sum over m=0..B-1 of 0.5 * 4^m = 0.5 * (4^B - 1)/3 * Delta^2.
        # Wait: exact mean squared error when replacing B bits with uniform random bits (given uniform true bits):
        # bit 0 only: 0.5 * Delta^2; bits 0..1: 2.5 * Delta^2; bits 0..2: 10.5 * Delta^2!
        # With Schur absorption factor (~0.35): multiply variance by schur_wt!
        schur_wt = float(np.sum(h_schur) / np.sum(h_raw))
        rms_b0 = 1e3 * np.sqrt(0.5 * (UNIT ** 2) * tail_sum)
        rms_b01 = 1e3 * np.sqrt(2.5 * (UNIT ** 2) * tail_sum)
        rms_b012 = 1e3 * np.sqrt(10.5 * (UNIT ** 2) * tail_sum)
        rms_b0_schur = rms_b0 * np.sqrt(schur_wt)
        rms_b01_schur = rms_b01 * np.sqrt(schur_wt)
        rms_b012_schur = rms_b012 * np.sqrt(schur_wt)
        col_quantiles[str(d_piv)] = dict(
            tail_stiffness_frac=tail_sum / tot_sum,
            raw_rms_b0_mHa=rms_b0,
            raw_rms_b01_mHa=rms_b01,
            raw_rms_b012_mHa=rms_b012,
            schur_rms_b0_mHa=rms_b0_schur,
            schur_rms_b01_mHa=rms_b01_schur,
            schur_rms_b012_mHa=rms_b012_schur,
        )
        print(f"[COL-TAIL d={d_piv:3d}] tail_frac={100*tail_sum/tot_sum:5.2f}% | "
              f"raw(b0/b01/b012)={rms_b0:5.1f}/{rms_b01:5.1f}/{rms_b012:5.1f} mHa | "
              f"schur-W={rms_b0_schur:5.1f}/{rms_b01_schur:5.1f}/{rms_b012_schur:5.1f} mHa")

    # 3. Carry-boundary cliff audit on real #48 angle words!
    # How many two-body words sit at or within +-1 of multiples of 2^m (carry boundaries)?
    w_tb = words[N:]
    carry_stats = {}
    for m in (6, 5, 4, 3):
        step = 1 << m
        rem = w_tb % step
        at_cliff = (rem == 0) | (rem == step - 1)
        near_cliff = (rem <= 1) | (rem >= step - 2)
        frac_all = float(np.mean(at_cliff))
        frac_stiff = float(np.sum(H_flat[at_cliff]) / np.sum(H_flat))
        frac_zero = float(np.mean((w_tb == 0) | (w_tb == 127) | (w_tb == 64) | (w_tb == 63)))
        carry_stats[f"bit_{m}"] = dict(
            step=step,
            frac_words_at_cliff=frac_all,
            frac_stiffness_at_cliff=frac_stiff,
            frac_words_within_2_of_cliff=float(np.mean(near_cliff)),
            frac_stiffness_within_2=float(np.sum(H_flat[near_cliff]) / np.sum(H_flat)),
        )
        print(f"[CARRY bit {m} (mod {step:2d})] words_at_cliff={100*frac_all:5.2f}% | "
              f"stiffness_at_cliff={100*frac_stiff:5.2f}% | within_2_stiff={100*carry_stats[f'bit_{m}']['frac_stiffness_within_2']:5.2f}%")

    # Specifically check distribution of w_tb mod 64 (modulo sign gauge!)
    mod64 = w_tb % 64
    near_0_or_32 = float(np.mean((mod64 <= 1) | (mod64 >= 63) | ((mod64 >= 31) & (mod64 <= 33))))
    stiff_near_0_or_32 = float(np.sum(H_flat[(mod64 <= 1) | (mod64 >= 63) | ((mod64 >= 31) & (mod64 <= 33))]) / np.sum(H_flat))
    print(f"[CARRY MOD 64] words near 0 or pi/2 (mod 64 in {{0,1,31,32,33,63}}): "
          f"count={100*near_0_or_32:.2f}%, stiffness={100*stiff_near_0_or_32:.2f}%")

    # 4. FP32 Cancellation Audit on real #48 residual (streaming row blocks so peak RSS < 240 MB!)
    Z_all = (u_tb.reshape(-1, N)[:, tp] * u_tb.reshape(-1, N)[:, tq]) * sc[None, :]
    Y64 = (W.transpose(0, 2, 1) @ Z_all.reshape(R, B, -1)).reshape(R * C, -1)
    L5 = l500["L500"]  # (2926, 500) FP64 = 11.7 MB
    npair = Y64.shape[1]
    rng = np.random.default_rng(42)
    dY64 = rng.standard_normal(Y64.shape)
    dY64 *= 1e-3 * np.linalg.norm(Y64) / np.linalg.norm(dY64)
    Y1_64 = Y64 + dY64
    Y32 = Y64.astype(np.float32)
    Y1_32 = Y1_64.astype(np.float32)
    dY32 = dY64.astype(np.float32)
    L5_32 = L5.astype(np.float32)

    # Stream in blocks of 256 rows of the 2926x2926 symmetric residual matrix (< 25 MB temp RAM!)
    blk = 256
    e2_64_sq = 0.0; e2_32_sq = 0.0; r0_diff_sq = 0.0
    g64 = np.zeros_like(Y64); g32 = np.zeros_like(Y64)
    e2_1_64_sq = 0.0; e2_1_std_sq = 0.0; e2_1_anc_sq = 0.0
    r1_std_diff_sq = 0.0; r1_anc_diff_sq = 0.0
    g1_64 = np.zeros_like(Y64); g1_std32 = np.zeros_like(Y64); g1_anc32 = np.zeros_like(Y64)
    for s0 in range(0, npair, blk):
        s1 = min(s0 + blk, npair)
        M64_b = L5[s0:s1] @ L5.T
        R64_b = Y64[:, s0:s1].T @ Y64 - M64_b
        e2_64_sq += float(np.sum(R64_b * R64_b))
        g64 += Y64[:, s0:s1] @ R64_b

        M32_b = (L5_32[s0:s1] @ L5_32.T)  # or M64_b.astype(np.float32)
        M32_b = M64_b.astype(np.float32)
        R32_b = Y32[:, s0:s1].T @ Y32 - M32_b
        e2_32_sq += float(np.sum(R32_b.astype(np.float64) ** 2))
        r0_diff_sq += float(np.sum((R32_b.astype(np.float64) - R64_b) ** 2))
        g32 += (Y32[:, s0:s1] @ R32_b).astype(np.float64)

        R1_64_b = Y1_64[:, s0:s1].T @ Y1_64 - M64_b
        e2_1_64_sq += float(np.sum(R1_64_b * R1_64_b))
        g1_64 += Y1_64[:, s0:s1] @ R1_64_b

        R1_std_b = Y1_32[:, s0:s1].T @ Y1_32 - M32_b
        e2_1_std_sq += float(np.sum(R1_std_b.astype(np.float64) ** 2))
        r1_std_diff_sq += float(np.sum((R1_std_b.astype(np.float64) - R1_64_b) ** 2))
        g1_std32 += (Y1_32[:, s0:s1] @ R1_std_b).astype(np.float64)

        R0_32_b = R64_b.astype(np.float32)
        R1_anc_b = R0_32_b + (Y32[:, s0:s1].T @ dY32) + (dY32[:, s0:s1].T @ Y1_32)
        e2_1_anc_sq += float(np.sum(R1_anc_b.astype(np.float64) ** 2))
        r1_anc_diff_sq += float(np.sum((R1_anc_b.astype(np.float64) - R1_64_b) ** 2))
        g1_anc32 += (Y1_32[:, s0:s1] @ R1_anc_b).astype(np.float64)

    e2_64 = float(np.sqrt(e2_64_sq))
    res_rel_err_fp32 = float(np.sqrt(r0_diff_sq) / e2_64)
    grad_rel_err_fp32 = float(np.linalg.norm(g32 - g64) / np.linalg.norm(g64))
    err2_jitter_fp32 = abs(e2_32_sq - e2_64_sq)

    e2_1_64 = float(np.sqrt(e2_1_64_sq))
    std_res_err = float(np.sqrt(r1_std_diff_sq) / e2_1_64)
    anc_res_err = float(np.sqrt(r1_anc_diff_sq) / e2_1_64)
    std_grad_err = float(np.linalg.norm(g1_std32 - g1_64) / np.linalg.norm(g1_64))
    anc_grad_err = float(np.linalg.norm(g1_anc32 - g1_64) / np.linalg.norm(g1_64))
    std_e2_abs = abs(float(np.sqrt(e2_1_std_sq)) - e2_1_64) * 1e3
    anc_e2_abs = abs(float(np.sqrt(e2_1_anc_sq)) - e2_1_64) * 1e3

    print(f"[FP32 AUDIT at Y0] e2_64={1e3*e2_64:.4f} mHa | std_res_rel={res_rel_err_fp32:.2e} | "
          f"std_grad_rel={grad_rel_err_fp32:.2e} | err2_jitter={err2_jitter_fp32:.2e}")
    print(f"[FP64-ANCHORED FP32 at Y0+dY (1e-3)] std_res_rel={std_res_err:.2e} vs anc_res_rel={anc_res_err:.2e} "
          f"({std_res_err/max(anc_res_err,1e-16):.1f}x better!)")
    print(f"[FP64-ANCHORED GRAD] std_grad_rel={std_grad_err:.2e} vs anc_grad_rel={anc_grad_err:.2e} "
          f"({std_grad_err/max(anc_grad_err,1e-16):.1f}x better!) | e2_err: {std_e2_abs:.3e} vs {anc_e2_abs:.3e} mHa")

    cur_mb, peak_mb = rss_mb()
    out = dict(
        stiffness=dict(
            raw_naive_7b_mHa=float(1e3 * np.sqrt(var_raw_7)),
            schur_exact_all_mHa=float(1e3 * np.sqrt(var_schur_7_all)),
            mean_schur_ratio_iso=float(schur_ratio_iso.mean()),
            mean_schur_ratio_tree_all=float(schur_ratio_tree.mean()),
            stiffness_weighted_schur_all=float(schur_wt),
            mean_tree_action=float(tree_action.mean()),
            max_tree_action=float(tree_action.max()),
        ),
        col_tail_piggyback_forecast=col_quantiles,
        carry_cliff=carry_stats,
        carry_mod64=dict(frac_words_near_0_or_32=near_0_or_32, frac_stiff_near_0_or_32=stiff_near_0_or_32),
        fp32_audit=dict(
            e2_64_mHa=1e3 * e2_64,
            y0_std_res_rel=res_rel_err_fp32,
            y0_std_grad_rel=grad_rel_err_fp32,
            y0_err2_jitter=err2_jitter_fp32,
            y1_std_res_rel=std_res_err,
            y1_anc_res_rel=anc_res_err,
            res_gain_x=std_res_err / max(anc_res_err, 1e-16),
            y1_std_grad_rel=std_grad_err,
            y1_anc_grad_rel=anc_grad_err,
            grad_gain_x=std_grad_err / max(anc_grad_err, 1e-16),
            y1_std_e2_abs_mHa=std_e2_abs,
            y1_anc_e2_abs_mHa=anc_e2_abs,
        ),
        rss_mb=cur_mb,
        peak_rss_mb=peak_mb,
        elapsed_s=round(time.time() - t0, 2),
    )
    (OUT_DIR / "01_forensic_autopsy.json").write_text(json.dumps(out, indent=2))
    print(f"[DONE] Saved 01_forensic_autopsy.json | peak RSS={peak_mb:.1f} MB | elapsed={out['elapsed_s']}s")


if __name__ == "__main__":
    main()
