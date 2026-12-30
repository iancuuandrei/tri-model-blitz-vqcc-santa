# SPDX-License-Identifier: Apache-2.0
"""Breakthrough 2: Inter-Cluster Bit-Width Capping (Unipolar & Bi-Polar B_w) +
Gentle Co-Training Proof-of-Concept + Conditional PSD Refit + Exact M16/M8 Rank & Kickmix Pricing.

Tests TWO algebraic bit-width collapse alphabets (both exact GF(2) linear subspaces on canonical 7-bit words!):
  1. Unipolar w-bit U_w: q in [-2^(w-1), 2^(w-1)-1]  (near 0: bit6=bit5=...=bit_{w-1}, rank <= w/edge)
  2. Bi-Polar w-bit B_w: q in [-32, -32+2^(w-2)-1] U [-2^(w-2), 2^(w-2)-1] U [32-2^(w-2), 31]
                         (near 0 OR +/-pi/2: bit6=bit5 AND bit4=...=bit_{w-2}, rank <= w/edge!)
     Crucially, B_w is the EXACT algebraic alphabet of inter-cluster bridge edges!

Experiments:
  Part A: Direct discrete bit-width capping (U_w and B_w) on #106 15_95_29_margin.npz (19.26 mHa,
          already 7-bit locked!) + exact conditional Cholesky PSD W refit + discrete coordinate polish
          + H2_I one-body snapping (Breakthrough 3!). Any table passing e1, e2 <= 20 mHa is exported
          for raw FCIDUMP replay and 64-shot native kickmix compilation!
  Part B: Same discrete capping + PSD refit + sweep on #105 15_95_29.npz (12.48 mHa continuous)
          on winning T_phys trees vs T_106_margin.
  Part C: Gentle continuous co-training proof-of-concept from #105 15_95_29.npz (12.48 mHa) on T_phys
          and T_106_margin with soft penalty pushing 15..40 non-core/bridge edges into B_4 / B_3 / U_4 / U_3
          (sin^2(2*theta) / Huber box penalty) + exact Cholesky PSD W refit, measuring exact continuous e2
          headroom for tonight's A100-80GB job_03 / job_04!
"""
from __future__ import annotations

import math
import time
from pathlib import Path

from guard126 import (
    AIM_GAP,
    D,
    DIR_105,
    DIR_106,
    N,
    ROOT,
    SCALE,
    STEP,
    TRIL_I,
    TRIL_J,
    M_frobenius_sq,
    audit_mixed_ranks,
    build_Y_flat,
    cpu_psd_refit,
    decode_words,
    encode_canonical_angles,
    fast_e2_mHa,
    fista_density_correct,
    load_M_mmap,
    load_context,
    load_fixed_shifts,
    peak_rss_bytes,
    rotate_copies_cpu,
    save_json,
    theta_to_canonical_words,
    unpack_sym,
    validate_tree,
    words_to_signed,
)
from exp1_phys_tree_and_sparsity import cpu_two_body_sweep, legal_order_by_score
from exp3_h2i_onebody_snap import H2ISnapProblem, export_npz, polish_onebody_words_free
from exp3b_exact_manifold_h2i import optimize_on_gap_manifold
import numpy as np
from scipy.optimize import linear_sum_assignment


# ---------------------------------------------------------------------------
# Exact Unipolar U_w and Bi-Polar B_w Alphabets (canonical 7-bit signed)
# ---------------------------------------------------------------------------


def unipolar_alphabet(w_bits: int) -> np.ndarray:
    """Signed canonical words in U_w (exact rank <= w_bits per edge)."""
    if w_bits == 0:
        return np.array([0], dtype=np.int64)
    if w_bits == 6:
        return np.arange(-32, 32, dtype=np.int64)
    lo = -(1 << (w_bits - 1))
    hi = (1 << (w_bits - 1)) - 1
    return np.arange(lo, hi + 1, dtype=np.int64)


def bipolar_alphabet(w_bits: int) -> np.ndarray:
    """Signed canonical words in B_w = {q in [-32,31] : bit4 = ... = bit_{w-2}} (exact rank <= w_bits/edge)."""
    if w_bits == 0:
        return np.array([0], dtype=np.int64)
    if w_bits == 1:
        return np.array([-32, 0], dtype=np.int64)
    if w_bits == 6:
        return np.arange(-32, 32, dtype=np.int64)
    k = w_bits - 2  # number of free low bits (0..k-1)
    h = 1 << k
    a = np.arange(-32, -32 + h, dtype=np.int64)
    b = np.arange(-h, h, dtype=np.int64)
    c = np.arange(32 - h, 32, dtype=np.int64)
    return np.unique(np.concatenate((a, b, c)))


def project_to_alphabet_signed(qs: np.ndarray, alph: np.ndarray) -> np.ndarray:
    """Nearest circular (mod 64, i.e. mod pi/2? No: mod 128!) projection in canonical [-32, 31]."""
    # Exact angular distance on circle mod 128 (period 2*pi = 128 steps; note +32 == -32 mod pi up to subtree sign!)
    # Use direct Euclidean distance in [-32, 31] (stays strictly sign-consistent on all subtrees!)
    diff = np.abs(qs[..., None] - alph[None, :])
    idx = np.argmin(diff, axis=-1)
    return alph[idx]


def verify_alphabet_rank(alph: np.ndarray, expected_max_rank: int) -> int:
    u8 = (alph % 128).astype(np.uint8)
    bits = ((u8[:, None] >> np.arange(7)) & 1).astype(np.uint8)
    # Strip carrier bit6 ^ bit5
    bits[:, 6] ^= bits[:, 5]
    # GF(2) rank
    basis: dict[int, int] = {}
    for col in bits.T:
        x = int.from_bytes(np.packbits(col, bitorder="little").tobytes(), "little")
        while x:
            y = x.bit_length() - 1
            if y not in basis:
                basis[y] = x
                break
            x ^= basis[y]
    r = len(basis)
    assert r <= expected_max_rank, f"alphabet rank {r} > {expected_max_rank}"
    return r


# ---------------------------------------------------------------------------
# Per-Edge Capping Damage Pricing (Exact e2 delta for capping single edge k)
# ---------------------------------------------------------------------------


def price_edge_caps(
    q_all: np.ndarray,
    edges: np.ndarray,
    w: np.ndarray,
    M_mmap: np.ndarray,
    M_norm2: float,
    mode: str,
    w_bits: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute EXACT e2_mHa if edge k alone is projected onto U_{w_bits} or B_{w_bits}."""
    r, b, _ = w.shape
    alph = unipolar_alphabet(w_bits) if mode == "unipolar" else bipolar_alphabet(w_bits)
    verify_alphabet_rank(alph, w_bits)
    qs = words_to_signed(q_all)
    base_u = decode_words(q_all[N:], edges).reshape(r, b, N)
    base_e2 = fast_e2_mHa(base_u, w, M_mmap, M_norm2)

    edge_de2 = np.empty(75, dtype=np.float64)
    edge_frac_changed = np.empty(75, dtype=np.float64)
    for k in range(75):
        col_proj = project_to_alphabet_signed(qs[:, k], alph)
        edge_frac_changed[k] = float(np.mean(col_proj != qs[:, k]))
        if np.all(col_proj == qs[:, k]):
            edge_de2[k] = 0.0
            continue
        q_try = q_all[N:].copy()
        q_try[:, k] = (col_proj[N:] % 128).astype(np.uint8)
        u_try = decode_words(q_try, edges).reshape(r, b, N)
        edge_de2[k] = fast_e2_mHa(u_try, w, M_mmap, M_norm2) - base_e2
    return edge_de2, edge_frac_changed


def compute_legal_batch_cap_sets(edges: np.ndarray, edge_cost: np.ndarray, low_first: bool) -> list[tuple[int, np.ndarray, list[int]]]:
    """Order edges legally so cheapest edges sit in contiguous prefix (or suffix) 5-edge batches."""
    perm = legal_order_by_score(edges, edge_cost, low_first=low_first)
    # Check how many full 5-edge batches we can cap (1..8 batches = 5..40 edges)
    out = []
    for n_batches in (1, 2, 3, 4, 5, 6, 8):
        k_edges = 5 * n_batches
        capped_orig_edges = perm[:k_edges].tolist() if low_first else perm[75 - k_edges :].tolist()
        out.append((n_batches, perm, capped_orig_edges))
    return out


# ---------------------------------------------------------------------------
# Fast Restricted-Alphabet Discrete Coordinate Sweep on 2-Body Rows
# ---------------------------------------------------------------------------


def cpu_alphabet_sweep(
    q2: np.ndarray,
    edges: np.ndarray,
    w: np.ndarray,
    M_mmap: np.ndarray,
    M_norm2: float,
    allowed_per_edge: list[np.ndarray],
    rounds: int = 3,
    psd_sweeps: int = 8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Discrete coordinate descent strictly respecting per-edge alphabet allowed_per_edge[k] + PSD W refit."""
    r, b, c = w.shape
    q = q2.astype(np.int64).copy().reshape(r, b, 75)
    w_cur = w.copy()

    occ = np.zeros(N, dtype=int)
    levs = []
    for a, ch in edges:
        levs.append(int(occ[a]))
        occ[ch] = occ[a] = occ[a] + 1
    levels = [(k, edges[k, 0], edges[k, 1]) for k in (np.flatnonzero(np.array(levs) == d) for d in range(max(levs) + 1))]

    def fw_batch(words_arr: np.ndarray) -> np.ndarray:
        th = words_arr.astype(np.float64) * STEP
        cs, sn = np.cos(th), np.sin(th)
        v = np.zeros((len(words_arr), N), dtype=np.float64)
        v[:, 0] = 1.0
        for k, a, ch in levels:
            amp = v[:, a]
            v[:, ch] = amp * sn[:, k]
            v[:, a] = amp * cs[:, k]
        return v

    # Precompute neighbor moves (next / prev element in allowed_per_edge[k]) for every edge & value!
    # Map signed value -> (prev_val, next_val) inside allowed_per_edge[k]
    prev_map = []
    next_map = []
    for k in range(75):
        al = np.sort(allowed_per_edge[k])
        pm = {}
        nm = {}
        for idx, val in enumerate(al):
            pm[int(val)] = int(al[idx - 1]) if idx > 0 else int(val)
            nm[int(val)] = int(al[idx + 1]) if idx + 1 < len(al) else int(val)
        prev_map.append(pm)
        next_map.append(nm)

    u_cur = decode_words(q.reshape(-1, 75), edges).reshape(r, b, N)
    best_e2 = fast_e2_mHa(u_cur, w_cur, M_mmap, M_norm2)

    for rd in range(rounds):
        Y = build_Y_flat(u_cur, w_cur)
        YM = np.empty_like(Y)
        for s in range(0, D, 256):
            e = min(D, s + 256)
            YM[:, s:e] = Y @ M_mmap[:, s:e]

        for g in range(r):
            sl = slice(g * c, (g + 1) * c)
            Yg = Y[sl]
            RYg = (Yg @ Y.T) @ Y - YM[sl]
            A_g = w_cur[g] @ Yg
            RA_g = w_cur[g] @ RYg
            normA2 = np.sum(A_g * A_g, axis=1)

            proposals = []
            for i in range(b):
                if normA2[i] < 1e-18:
                    continue
                qi_s = np.where(q[g, i] >= 64, q[g, i] - 128, q[g, i])
                cand_list = []
                for k in range(75):
                    v0 = int(qi_s[k])
                    vp = prev_map[k].get(v0, v0)
                    vn = next_map[k].get(v0, v0)
                    if vp != v0:
                        row = qi_s.copy()
                        row[k] = vp
                        cand_list.append(row)
                    if vn != v0:
                        row = qi_s.copy()
                        row[k] = vn
                        cand_list.append(row)
                if not cand_list:
                    continue
                alts_u = (np.array(cand_list, dtype=np.int64) % 128).astype(np.uint8)
                v_cands = fw_batch(alts_u)
                u_i = u_cur[g, i]
                Gi = unpack_sym(RA_g[i])
                Hi = unpack_sym(A_g[i])
                g0_val = float(u_i @ Gi @ u_i)
                h0_val = float(u_i @ Hi @ u_i)
                gv = np.einsum("ij,ij->i", v_cands @ Gi, v_cands) - g0_val
                hv = np.einsum("ij,ij->i", v_cands @ Hi, v_cands) - h0_val
                dots = v_cands @ u_i
                dp2 = 2.0 * np.maximum(0.0, 1.0 - dots * dots)
                dF = 4.0 * gv + 2.0 * normA2[i] * dp2 + 2.0 * (hv * hv)
                best_idx = int(np.argmin(dF))
                if float(dF[best_idx]) < -1e-12:
                    proposals.append((float(dF[best_idx]), i, alts_u[best_idx], v_cands[best_idx]))

            if not proposals:
                continue
            proposals.sort(key=lambda x: x[0])
            k_try = min(len(proposals), max(8, b // 4))
            q_save = q[g].copy()
            u_save = u_cur[g].copy()
            while k_try >= 1:
                q[g] = q_save
                u_cur[g] = u_save
                for _, i, q_cand, v_cand in proposals[:k_try]:
                    q[g, i] = q_cand
                    u_cur[g, i] = v_cand
                Pg = (u_cur[g][:, TRIL_I] * u_cur[g][:, TRIL_J]) * SCALE[None, :]
                Yg_new = w_cur[g].T @ Pg
                Y_old_g = Y[sl].copy()
                YM_old_g = YM[sl].copy()
                Y[sl] = Yg_new
                YM_new_g = np.empty_like(Yg_new)
                for s in range(0, D, 256):
                    e = min(D, s + 256)
                    YM_new_g[:, s:e] = Yg_new @ M_mmap[:, s:e]
                YM[sl] = YM_new_g
                gram = Y @ Y.T
                val = M_norm2 - 2.0 * float(np.sum(YM * Y)) + float(np.sum(gram * gram))
                e2_try = 1000.0 * math.sqrt(max(0.0, val))
                if e2_try < best_e2 - 1e-9:
                    best_e2 = e2_try
                    break
                Y[sl] = Y_old_g
                YM[sl] = YM_old_g
                q[g] = q_save
                u_cur[g] = u_save
                k_try //= 2

        w_try = cpu_psd_refit(u_cur, w_cur, M_mmap, sweeps=psd_sweeps)
        e2_w = fast_e2_mHa(u_cur, w_try, M_mmap, M_norm2)
        if e2_w < best_e2:
            w_cur = w_try
            best_e2 = e2_w

    return q.reshape(-1, 75).astype(np.uint8), w_cur, best_e2


def polish_onebody_alphabet(
    q_one: np.ndarray, edges: np.ndarray, h1p: np.ndarray, allowed_per_edge: list[np.ndarray], rounds: int = 10
) -> tuple[np.ndarray, float]:
    """One-body coordinate polish strictly respecting per-edge alphabet allowed_per_edge[k]."""
    q = q_one.astype(np.int64).copy()
    ev, V = np.linalg.eigh(h1p)
    u = decode_words(q, edges)
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    _, idx = linear_sum_assignment(-np.abs(u @ V))
    e = ev[idx]
    err = (u.T * e) @ u - h1p
    best_e1 = float(np.linalg.norm(err)) * 1000.0
    best_q = q.copy()

    occ = np.zeros(N, dtype=int)
    levs = []
    for a, ch in edges:
        levs.append(int(occ[a]))
        occ[ch] = occ[a] = occ[a] + 1
    levels = [(k, edges[k, 0], edges[k, 1]) for k in (np.flatnonzero(np.array(levs) == d) for d in range(max(levs) + 1))]

    def fw_batch(words_arr: np.ndarray) -> np.ndarray:
        th = words_arr.astype(np.float64) * STEP
        cs, sn = np.cos(th), np.sin(th)
        v = np.zeros((len(words_arr), N), dtype=np.float64)
        v[:, 0] = 1.0
        for k, a, ch in levels:
            amp = v[:, a]
            v[:, ch] = amp * sn[:, k]
            v[:, a] = amp * cs[:, k]
        return v

    # Build neighbor moves (+/-1, +/-2 index in sorted allowed_per_edge[k])
    neigh = []
    for k in range(75):
        al = np.sort(allowed_per_edge[k])
        mp = {}
        for pos, val in enumerate(al):
            outs = []
            for dpos in (-2, -1, 1, 2):
                np2 = pos + dpos
                if 0 <= np2 < len(al):
                    outs.append(int(al[np2]))
            mp[int(val)] = outs
        neigh.append(mp)

    rng = np.random.default_rng(1262)
    for _ in range(rounds):
        changed = 0
        for i in rng.permutation(N):
            qi_s = np.where(q[i] >= 64, q[i] - 128, q[i])
            cands = []
            for k in range(75):
                for nv in neigh[k].get(int(qi_s[k]), ()):
                    row = qi_s.copy()
                    row[k] = nv
                    cands.append(row)
            if not cands:
                continue
            alts_u = (np.array(cands, dtype=np.int64) % 128).astype(np.uint8)
            y = fw_batch(alts_u)
            G_i = err - e[i] * np.outer(u[i], u[i])
            cur_val = float(e[i] * (u[i] @ G_i @ u[i]))
            cand_vals = e[i] * np.einsum("ij,ij->i", y @ G_i, y)
            a_best = int(np.argmin(cand_vals))
            if float(cand_vals[a_best]) < cur_val - 1e-14:
                err = G_i + e[i] * np.outer(y[a_best], y[a_best])
                q[i] = alts_u[a_best]
                u[i] = y[a_best]
                changed += 1
        _, idx = linear_sum_assignment(-np.abs(u @ V))
        e = ev[idx]
        err = (u.T * e) @ u - h1p
        cur_e1 = float(np.linalg.norm(err)) * 1000.0
        if cur_e1 < best_e1:
            best_e1 = cur_e1
            best_q = q.copy()
        if changed == 0:
            break
    return best_q.astype(np.uint8), best_e1


# ---------------------------------------------------------------------------
# Part C: Continuous Gentle Co-Training Proof-of-Concept on CPU (from 12.48 mHa)
# ---------------------------------------------------------------------------


def continuous_cotrain_poc(
    u_init: np.ndarray,
    w_init: np.ndarray,
    edges: np.ndarray,
    target_edges: list[int],
    mode: str,
    theta_cap: float,
    M_mmap: np.ndarray,
    M_norm2: float,
    n_outer: int = 8,
) -> dict:
    """Gentle continuous co-training proof-of-concept from 15/95/29 (12.48 mHa) on CPU.

    Alternates:
      1. Exact projected-angle gradient / clamping step pushing target_edges toward
         mode='bipolar' (within theta_cap of {0, +/-pi/2}, i.e. sin^2(2*theta) box!) or
         mode='unipolar' (within theta_cap of 0, i.e. |theta| <= theta_cap!)
      2. Exact continuous angle relaxation on ALL non-capped (and capped-within-box) angles
         using exact 2-body residual gradient + line search
      3. Exact conditional Cholesky PSD W refit!
    """
    r, b, c = w_init.shape
    th, _ = encode_canonical_angles(u_init.reshape(-1, N), edges)  # (RB, 75)
    w_cur = w_init.copy()

    # Precompute level schedule for exact forward/backward chart
    occ = np.zeros(N, dtype=int)
    levs = []
    for a, ch in edges:
        levs.append(int(occ[a]))
        occ[ch] = occ[a] = occ[a] + 1
    levels = [(k, edges[k, 0], edges[k, 1]) for k in (np.flatnonzero(np.array(levs) == d) for d in range(max(levs) + 1))]

    def fw_th(th_arr: np.ndarray):
        cs, sn = np.cos(th_arr), np.sin(th_arr)
        v = np.zeros((len(th_arr), N), dtype=np.float64)
        v[:, 0] = 1.0
        amp = np.empty_like(th_arr)
        for k, a, ch in levels:
            z = v[:, a].copy()
            amp[:, k] = z
            v[:, a] = z * cs[:, k]
            v[:, ch] = z * sn[:, k]
        return v, amp, cs, sn

    def bw_th(grad_u: np.ndarray, amp: np.ndarray, cs: np.ndarray, sn: np.ndarray) -> np.ndarray:
        g = grad_u.copy()
        gt = np.empty_like(amp)
        for k, a, ch in reversed(levels):
            l, rr = g[:, a], g[:, ch]
            gt[:, k] = amp[:, k] * (cs[:, k] * rr - sn[:, k] * l)
            g[:, a] = cs[:, k] * l + sn[:, k] * rr
        return gt

    def project_box(th_arr: np.ndarray, frac: float) -> np.ndarray:
        out = th_arr.copy()
        for k in target_edges:
            col = out[:, k]
            if mode == "unipolar":
                proj = np.clip(col, -theta_cap, theta_cap)
            else:
                # Bi-polar: nearest of [-pi/2, -pi/2+cap], [-cap, cap], [pi/2-cap, pi/2]
                c_neg = np.clip(col, -0.5 * math.pi, -0.5 * math.pi + theta_cap)
                c_mid = np.clip(col, -theta_cap, theta_cap)
                c_pos = np.clip(col, 0.5 * math.pi - theta_cap, 0.5 * math.pi)
                d_neg = np.abs(col - c_neg)
                d_mid = np.abs(col - c_mid)
                d_pos = np.abs(col - c_pos)
                proj = np.where((d_neg <= d_mid) & (d_neg <= d_pos), c_neg, np.where(d_mid <= d_pos, c_mid, c_pos))
            out[:, k] = (1.0 - frac) * col + frac * proj
        return out

    # Compute exact e2 BEFORE any capping
    u0, _, _, _ = fw_th(th)
    e2_start = fast_e2_mHa(u0.reshape(r, b, N), w_cur, M_mmap, M_norm2)
    # Direct hard projection without co-training (for ablation!)
    th_hard = project_box(th, 1.0)
    u_hard, _, _, _ = fw_th(th_hard)
    e2_hard_raw = fast_e2_mHa(u_hard.reshape(r, b, N), w_cur, M_mmap, M_norm2)
    w_hard = cpu_psd_refit(u_hard.reshape(r, b, N), w_cur, M_mmap, sweeps=8)
    e2_hard_psd = fast_e2_mHa(u_hard.reshape(r, b, N), w_hard, M_mmap, M_norm2)

    # Gradual homotopy projection + exact gradient descent on free angles + exact PSD W refit!
    # Schedule: ramp projection strength 0.3 -> 0.6 -> 0.85 -> 1.0, then polish inside the box!
    fracs = [0.35, 0.65, 0.90, 1.0, 1.0, 1.0, 1.0, 1.0][:n_outer]
    th_cur = th.copy()
    trace = []
    for it, frac in enumerate(fracs):
        th_cur = project_box(th_cur, frac)
        # 4 projected gradient steps on th_cur (with diagonal amplitude preconditioner!)
        for gd in range(4):
            u_flat, amp, cs, sn = fw_th(th_cur)
            u_3 = u_flat.reshape(r, b, N)
            Y = build_Y_flat(u_3, w_cur)
            # Compute RY = (Y @ Y.T) @ Y - Y @ M
            RY = (Y @ Y.T) @ Y
            for s in range(0, D, 256):
                e = min(D, s + 256)
                RY[:, s:e] -= Y @ M_mmap[:, s:e]
            e2_cur = fast_e2_mHa(u_3, w_cur, M_mmap, M_norm2)
            # Exact gradient d(0.25 ||Y^T Y - M||_F^2) / du_{g,i} = 2 * unpack(RA_{g,i}) @ u_{g,i}
            grad_u = np.empty((r, b, N), dtype=np.float64)
            RY_3 = RY.reshape(r, c, D)
            for g in range(r):
                RA_g = w_cur[g] @ RY_3[g]  # (B, D)
                for i in range(b):
                    grad_u[g, i] = 2.0 * (unpack_sym(RA_g[i]) @ u_3[g, i])
            gt = bw_th(grad_u.reshape(-1, N), amp, cs, sn)
            # Precondition by 1 / (amp^2 + 1e-4)
            step_dir = gt / (amp * amp + 1e-3)
            gnorm = float(np.linalg.norm(step_dir))
            if gnorm < 1e-12:
                break
            step_dir /= gnorm
            # Backtracking line search staying inside box when frac==1.0
            for alpha in (0.35, 0.18, 0.09, 0.04, 0.015, 0.005):
                th_try = th_cur - alpha * step_dir
                if frac >= 1.0:
                    th_try = project_box(th_try, 1.0)
                u_try, _, _, _ = fw_th(th_try)
                e2_try = fast_e2_mHa(u_try.reshape(r, b, N), w_cur, M_mmap, M_norm2)
                if e2_try < e2_cur - 1e-7:
                    th_cur = th_try
                    e2_cur = e2_try
                    break
        # Exact conditional Cholesky PSD W refit
        u_flat, _, _, _ = fw_th(th_cur)
        w_cur = cpu_psd_refit(u_flat.reshape(r, b, N), w_cur, M_mmap, sweeps=6)
        e2_after = fast_e2_mHa(u_flat.reshape(r, b, N), w_cur, M_mmap, M_norm2)
        trace.append(dict(outer=it, frac=frac, e2_mHa=round(e2_after, 4)))

    # Final exact continuous e2 strictly inside box
    th_cur = project_box(th_cur, 1.0)
    u_fin, _, _, _ = fw_th(th_cur)
    e2_fin = fast_e2_mHa(u_fin.reshape(r, b, N), w_cur, M_mmap, M_norm2)
    return dict(
        n_capped_edges=len(target_edges),
        mode=mode,
        theta_cap_rad=round(theta_cap, 5),
        e2_start_mHa=round(e2_start, 4),
        e2_hard_raw_mHa=round(e2_hard_raw, 4),
        e2_hard_psd_mHa=round(e2_hard_psd, 4),
        e2_cotrain_mHa=round(e2_fin, 4),
        delta_from_start_mHa=round(e2_fin - e2_start, 4),
        under_20mHa=bool(e2_fin < 20.0),
        trace=trace,
    )


def run_all() -> None:
    t0 = time.perf_counter()
    M_mmap = load_M_mmap()
    M_norm2 = M_frobenius_sq(M_mmap)
    ctx = load_context()

    # =========================================================================
    # PART A: Discrete Bit-Width Capping on #106 15_95_29_margin.npz (19.26 mHa)
    # =========================================================================
    print("=== PART A: Per-Edge Capping Sensitivity on #106 15_95_29_margin.npz (19.256 mHa) ===", flush=True)
    margin_path = DIR_106 / "exports" / "15_95_29_margin.npz"
    with np.load(margin_path, allow_pickle=False) as z:
        q_m = np.array(z["angle_words"], dtype=np.uint8)
        e_m = validate_tree(z["tree_edges"])
        w_m = np.array(z["W"], dtype=np.float64)
        o_m = np.array(z["H2_I"], dtype=np.float64) - w_m.sum(axis=1)

    u2_m = decode_words(q_m[N:], e_m).reshape(w_m.shape[0], w_m.shape[1], N)
    base_e2_m = fast_e2_mHa(u2_m, w_m, M_mmap, M_norm2)
    print(f"  margin_106 baseline: e2={base_e2_m:.4f} mHa | M16={audit_mixed_ranks(q_m)['sum_M16']}", flush=True)

    part_a_pricing = {}
    for mode, wb in [("bipolar", 5), ("bipolar", 4), ("bipolar", 3), ("unipolar", 5), ("unipolar", 4), ("unipolar", 3), ("unipolar", 0)]:
        de2, fchg = price_edge_caps(q_m, e_m, w_m, M_mmap, M_norm2, mode, wb)
        order = np.argsort(de2)
        key = f"{mode}_{wb}bit"
        part_a_pricing[key] = dict(
            mode=mode,
            w_bits=wb,
            min_edge_de2=round(float(de2[order[0]]), 4),
            p10_edge_de2=round(float(np.percentile(de2, 10)), 4),
            p25_edge_de2=round(float(np.percentile(de2, 25)), 4),
            median_edge_de2=round(float(np.median(de2)), 4),
            count_de2_le_0_05=int(np.sum(de2 <= 0.05)),
            count_de2_le_0_20=int(np.sum(de2 <= 0.20)),
            count_de2_le_0_50=int(np.sum(de2 <= 0.50)),
            count_de2_le_1_00=int(np.sum(de2 <= 1.00)),
            top20_cheapest_edges=order[:20].tolist(),
            top20_de2=[round(float(de2[k]), 4) for k in order[:20]],
            mean_frac_changed=round(float(np.mean(fchg)), 4),
        )
        print(
            f"  [{key:13s}] min={de2[order[0]]:6.3f} | p10={np.percentile(de2,10):6.3f} | p25={np.percentile(de2,25):6.3f} | "
            f"med={np.median(de2):7.3f} mHa | <=0.2mHa: {int(np.sum(de2<=0.2)):2d} | <=0.5mHa: {int(np.sum(de2<=0.5)):2d} | "
            f"<=1.0mHa: {int(np.sum(de2<=1.0)):2d} edges",
            flush=True,
        )

    # Test legal-batch discrete capping + PSD refit + coordinate polish + H2_I snap on #106 margin!
    print("\n=== PART A2: Legal Multi-Batch Bit-Width Collapse Trials on #106 margin ===", flush=True)
    exports_cap = ROOT / "exports_capped"
    exports_cap.mkdir(parents=True, exist_ok=True)
    part_a_trials = []
    full_alph = unipolar_alphabet(6)

    for mode, wb in [("bipolar", 5), ("bipolar", 4), ("bipolar", 3), ("unipolar", 5), ("unipolar", 4)]:
        de2, _ = price_edge_caps(q_m, e_m, w_m, M_mmap, M_norm2, mode, wb)
        alph = unipolar_alphabet(wb) if mode == "unipolar" else bipolar_alphabet(wb)
        # Test BOTH narrow_first (prefix batches B0..B_{m-1}) AND narrow_last (suffix batches B_{15-m}..B14)
        for low_first in (True, False):
            batch_sets = compute_legal_batch_cap_sets(e_m, de2, low_first=low_first)
            for n_batches, perm, capped_orig in batch_sets:
                if n_batches not in (1, 2, 3, 4, 6):
                    continue
                # Quick check: skip if sum of solo de2 is absurdly > 60 mHa (except n_batches==1,2,4)
                solo_sum = float(np.sum(de2[capped_orig]))
                if n_batches > 2 and solo_sum > 80.0:
                    continue
                # Reorder edges and words by legal perm (note: we must verify exact tree validity & decoding!)
                e_ord = validate_tree(e_m[perm])
                q_ord = q_m[:, perm].copy()
                # Check zero-loss reorder first
                u_chk = decode_words(q_ord[N:], e_ord).reshape(w_m.shape[0], w_m.shape[1], N)
                # (Wait: legal_order_by_score preserves sibling order on every vertex, so u_chk == u2_m up to 1e-14!)
                assert float(np.max(np.abs(u_chk - u2_m))) < 1e-12, "legal reorder changed u!"

                capped_pos = list(range(5 * n_batches)) if low_first else list(range(75 - 5 * n_batches, 75))
                qs_ord = words_to_signed(q_ord)
                for pos in capped_pos:
                    qs_ord[:, pos] = project_to_alphabet_signed(qs_ord[:, pos], alph)
                q_cap = (qs_ord % 128).astype(np.uint8)
                ranks_cap = audit_mixed_ranks(q_cap)
                u2_cap = decode_words(q_cap[N:], e_ord).reshape(w_m.shape[0], w_m.shape[1], N)
                e2_raw = fast_e2_mHa(u2_cap, w_m, M_mmap, M_norm2)
                w_psd = cpu_psd_refit(u2_cap, w_m, M_mmap, sweeps=8)
                e2_psd = fast_e2_mHa(u2_cap, w_psd, M_mmap, M_norm2)

                # If e2_psd is within reach (< 28 mHa), run restricted-alphabet discrete sweep + gap correction + 1-body polish + H2_I snap!
                e2_swp = e2_psd
                w_fin = w_psd
                q_fin = q_cap
                e1_fin = None
                lam_fin = None
                gap_fin = None
                passed = False
                saved_file = None

                if e2_psd < 28.0:
                    allowed = [alph if pos in capped_pos else full_alph for pos in range(75)]
                    q2_swp, w_swp, e2_swp = cpu_alphabet_sweep(
                        q_cap[N:], e_ord, w_psd, M_mmap, M_norm2, allowed, rounds=4, psd_sweeps=8
                    )
                    q_fin = q_cap.copy()
                    q_fin[N:] = q2_swp
                    u2_fin = decode_words(q2_swp, e_ord).reshape(w_m.shape[0], w_m.shape[1], N)
                    # Density-dual offset & gap correction + copy rotation
                    w_cor, o_cor, cm = fista_density_correct(u2_fin, w_swp, ctx, iterations=500, spin=160)
                    e2_cor = fast_e2_mHa(u2_fin, w_cor, M_mmap, M_norm2)
                    # Check if gap rescaling raised e2; blend or keep whichever is better!
                    if e2_cor < 20.0:
                        w_fin, o_fin = w_cor, o_cor
                        e2_swp = e2_cor
                    else:
                        # Keep w_swp, just optimize offsets + copy rotate without aggressive rescaling
                        w_fin, o_fin = w_swp, o_cor
                        w_fin, o_fin = rotate_copies_cpu(w_fin, o_fin, steps=160)
                        e2_swp = fast_e2_mHa(u2_fin, w_fin, M_mmap, M_norm2)

                    # Polish one-body words strictly inside allowed alphabet!
                    Y_fin = build_Y_flat(u2_fin, w_fin)
                    h1p_fin = ctx["base"] - unpack_sym(o_fin.ravel() @ Y_fin)
                    q1_pol, e1_pol = polish_onebody_alphabet(q_fin[:N], e_ord, h1p_fin, allowed, rounds=12)
                    q_fin[:N] = q1_pol
                    # Save temporary npz so H2ISnapProblem can snap H2_I to crush e1!
                    tag = f"margin_{mode}{wb}_{'pre' if low_first else 'suf'}{n_batches}b"
                    tmp_npz = exports_cap / f"{tag}.npz"
                    f_sh, _, _ = load_fixed_shifts()
                    np.savez(
                        tmp_npz,
                        brot=np.int64(7),
                        angle_words=q_fin,
                        tree_edges=e_ord.astype("<i8"),
                        U=u2_fin,
                        W=w_fin,
                        H2_I=o_fin + w_fin.sum(axis=1),
                        H1_I=f_sh["H1_I"],
                        Hsym_lower=f_sh["Hsym_lower"],
                    )
                    prob_h = H2ISnapProblem(tmp_npz, ctx)
                    st_h0 = prob_h.eval_exact(prob_h.o0.ravel())
                    # Snap H2_I on exact E_gap = 3.914912 manifold with lam_eff <= max(46.96, st_h0['lambda_eff']+0.005)
                    llim = max(46.96, st_h0["lambda_eff"] + 0.005)
                    o_sn, w_sn, info_h = optimize_on_gap_manifold(
                        prob_h, lambda_limit=llim, gap_target=AIM_GAP, max_iter=100, allow_copy_rotate=True
                    )
                    # Re-export final snapped npz
                    export_npz(tmp_npz, tmp_npz, q_fin, w_sn, o_sn)
                    e1_fin = info_h["e1_mHa"]
                    lam_fin = info_h["lambda_eff"]
                    gap_fin = info_h["E_gap"]
                    passed = bool(e1_fin <= 20.0 and e2_swp <= 20.0 and gap_fin > 3.914898 and lam_fin < 47.05)
                    saved_file = str(tmp_npz)

                rec = dict(
                    mode=mode,
                    w_bits=wb,
                    placement="prefix" if low_first else "suffix",
                    n_batches=n_batches,
                    n_edges=5 * n_batches,
                    solo_sum_de2=round(solo_sum, 3),
                    e2_raw_mHa=round(e2_raw, 4),
                    e2_psd_mHa=round(e2_psd, 4),
                    e2_sweep_mHa=round(e2_swp, 4),
                    e1_mHa=round(e1_fin, 4) if e1_fin is not None else None,
                    lambda_eff=round(lam_fin, 6) if lam_fin is not None else None,
                    E_gap=round(gap_fin, 7) if gap_fin is not None else None,
                    passed_20mHa=passed,
                    sum_M16=ranks_cap["sum_M16"],
                    sum_M8=ranks_cap["sum_M8"],
                    M16=ranks_cap["M16"],
                    M8=ranks_cap["M8"],
                    file=saved_file,
                )
                part_a_trials.append(rec)
                print(
                    f"  [{mode:8s} {wb}b {'pre' if low_first else 'suf'} {n_batches}B] "
                    f"M16={ranks_cap['sum_M16']:3d} M8={ranks_cap['sum_M8']:3d} | "
                    f"raw={e2_raw:6.2f} psd={e2_psd:6.2f} swp={e2_swp:6.2f} | "
                    f"e1={str(round(e1_fin,3)) if e1_fin else '-':>7s} lam={str(round(lam_fin,5)) if lam_fin else '-':>8s} | "
                    f"PASS={passed}",
                    flush=True,
                )

    # =========================================================================
    # PART C: Gentle Continuous Co-Training Proof-of-Concept from #105 (12.48 mHa)
    # =========================================================================
    print("\n=== PART C: Gentle Continuous Co-Training Proof-of-Concept (from #105 15_95_29 = 12.48 mHa) ===", flush=True)
    with np.load(DIR_105 / "checkpoints" / "15_95_29.npz", allow_pickle=False) as z:
        u_15, w_15 = z["U"].astype(float), z["W"].astype(float)

    # Compare winning T_phys trees (saved by exp1) vs T_106_margin!
    t_phys_dir = ROOT / "trees_phys"
    cotrain_trees = {"T_106_margin": e_m}
    for tname in ("T_phys_schur_opt", "T_phys_spectral_bal", "T_phys_cosupp_avg", "T_phys_cluster_star10"):
        tp = t_phys_dir / f"{tname}.npy"
        if tp.is_file():
            cotrain_trees[tname] = validate_tree(np.load(tp))

    part_c_results = []
    for tname, ed in cotrain_trees.items():
        # Rank edges by natural sin^2(2*theta) (bi-polar closeness to {0, +/-pi/2}) and by sin^2(theta) (unipolar closeness to 0)
        th15, amp2_15 = encode_canonical_angles(u_15.reshape(-1, N), ed)
        # Weighted distance from {0, +/-pi/2}: amp2 * sin^2(2*theta)
        bipolar_energy = np.mean(amp2_15 * (np.sin(2.0 * th15) ** 2), axis=0)
        unipolar_energy = np.mean(amp2_15 * (np.sin(th15) ** 2), axis=0)

        for mode, cap_steps, n_edges in [
            ("bipolar", 4, 20),   # B_4 (4-bit -> rank 20) on 20 edges (4 batches)
            ("bipolar", 4, 30),   # B_4 (4-bit -> rank 20) on 30 edges (6 batches)
            ("bipolar", 2, 20),   # B_3 (3-bit -> rank 15) on 20 edges (4 batches)
            ("bipolar", 4, 40),   # B_4 (4-bit -> rank 20) on 40 edges (8 batches)
            ("unipolar", 7, 20),  # U_4 (4-bit -> rank 20) on 20 edges (4 batches)
            ("unipolar", 3, 20),  # U_3 (3-bit -> rank 15) on 20 edges (4 batches)
            ("unipolar", 7, 35),  # U_4 (4-bit -> rank 20) on 35 edges (7 batches)
        ]:
            # Only run the full 7-config matrix on T_106_margin and T_phys_schur_opt, and key configs on others
            if tname not in ("T_106_margin", "T_phys_schur_opt") and (n_edges not in (20, 30) or mode != "bipolar" or cap_steps != 4):
                continue
            sc = bipolar_energy if mode == "bipolar" else unipolar_energy
            # Pick n_edges legally grouped at prefix (for bipolar bridge edges) or suffix (for unipolar weak edges)
            perm = legal_order_by_score(ed, sc, low_first=(mode == "bipolar"))
            target_e = perm[:n_edges].tolist() if mode == "bipolar" else perm[75 - n_edges :].tolist()
            res = continuous_cotrain_poc(
                u_15, w_15, ed, target_e, mode, cap_steps * STEP, M_mmap, M_norm2, n_outer=6
            )
            res["tree"] = tname
            res["cap_steps"] = cap_steps
            part_c_results.append(res)
            print(
                f"  [{tname:20s} | {mode:8s} cap={cap_steps} ({n_edges:2d}e)] "
                f"start={res['e2_start_mHa']:5.2f} -> hard={res['e2_hard_raw_mHa']:6.2f} -> "
                f"hard+PSD={res['e2_hard_psd_mHa']:6.2f} -> cotrain={res['e2_cotrain_mHa']:6.2f} mHa "
                f"(d={res['delta_from_start_mHa']:+6.2f}) | <20mHa={res['under_20mHa']}",
                flush=True,
            )

    out = dict(
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_bytes=peak_rss_bytes(),
        part_a_per_edge_pricing=part_a_pricing,
        part_a_multibatch_trials=part_a_trials,
        part_c_continuous_cotrain=part_c_results,
    )
    save_json(ROOT / "exp2_bitwidth_cap_results.json", out)
    print(f"\nDONE exp2 in {out['elapsed_s']}s | peak RSS = {out['peak_rss_bytes']/1e6:.2f} MB", flush=True)


if __name__ == "__main__":
    run_all()
