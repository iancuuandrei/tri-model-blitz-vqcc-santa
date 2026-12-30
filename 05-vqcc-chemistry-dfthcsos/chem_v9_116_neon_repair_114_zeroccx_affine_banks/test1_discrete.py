# SPDX-License-Identifier: Apache-2.0
"""Test 1a & 1b: Discrete 7-Bit Affine High-Mask (A*h) and Per-Bank Pure-High Mask (C_h).

Tests exact 7-bit integer angle tables (q in 0..127, theta = q * pi / 64):
  (1a) W[h, l] = W_base[pi(h), l] ^ (A * h)   (Zero-CCX affine high-address XOR mask, 7x525 bits)
       tested with BOTH pi(h) = h % K ('mod') AND GF-twisted pi(h) ('twist')
  (1b) W[h, l] = W_base[pi(h), l] ^ C_h       (Arbitrary per-bank pure-high XOR mask, H16x525 bits)

Preserves the exact 76 one-body rows (a = 0..75) as explicit exceptions.
Alternates:
  - Exact conditional PSD sweeps on W (cov_psd_sweeps)
  - Exact full-angle Givens non-local MSB/sign/quadrant flip search (exact u'^T H u' scoring!)
  - Local tangent-quadratic discrete coordinate updates on W_base and A/C_h
with full FP64 residual acceptance checks on every batch.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from core116 import (
    D,
    N,
    WORK_DIR,
    arrange_balanced_donors,
    backprop_theta,
    build_Y,
    cov_psd_sweeps,
    decode_words,
    encode_words,
    err_e2_mha,
    eval_metrics,
    grad_u_w,
    load_baseline,
    make_pi_map,
    peak_rss_bytes,
    proj_P,
    relax_psd_span,
    unpack_sym,
)

LOG_PATH = WORK_DIR / "test1_discrete.jsonl"
STEP_RAD = math.pi / 64.0
ALL_128 = np.arange(128, dtype=np.uint8)
# Exact 2pi-periodic cosine distance table (128 x 128)
COS_DIST = 1.0 - np.cos((ALL_128[:, None].astype(np.float64) - ALL_128[None, :].astype(np.float64)) * STEP_RAD)


def _setup_banks(n_2b: int, K: int, pi_mode: str):
    a = np.arange(N, N + n_2b, dtype=np.int64)
    h_idx = a // 16
    l_idx = a % 16
    H16 = int(h_idx.max()) + 1
    pi = make_pi_map(H16, K, mode=pi_mode)
    d_idx = pi[h_idx]
    slot = d_idx * 16 + l_idx
    own_slots, inv_slot = np.unique(slot, return_inverse=True)
    # Precompute bank -> row indices and slot -> row indices
    bank_rows = [np.flatnonzero(h_idx == h) for h in range(H16)]
    slot_rows = [np.flatnonzero(inv_slot == s) for s in range(len(own_slots))]
    H_bits = np.stack([(np.arange(H16) >> b) & 1 for b in range(7)], axis=1).astype(np.uint8)
    return h_idx, l_idx, H16, pi, own_slots, inv_slot, bank_rows, slot_rows, H_bits


def _affine_masks(A_mat: np.ndarray, H_bits: np.ndarray) -> np.ndarray:
    """Compute C[h, col] = XOR_{b: H_bits[h,b]==1} A_mat[b, col], shape (H16, 75) uint8."""
    H16 = H_bits.shape[0]
    C = np.zeros((H16, N - 1), dtype=np.uint8)
    for b in range(7):
        sel = H_bits[:, b] == 1
        if np.any(sel):
            C[sel] ^= A_mat[b]
    return C


def _target_xor_init_perbank(q_tgt: np.ndarray, inv_slot: np.ndarray, h_idx: np.ndarray, n_own: int, H16: int, bank_rows, slot_rows):
    """Exact alternating coordinate minimization of circular angle distance for W_base ^ C_h ~= q_tgt."""
    W_base = np.zeros((n_own, N - 1), dtype=np.uint8)
    C_bank = np.zeros((H16, N - 1), dtype=np.uint8)
    # Seed W_base from first row in each slot
    for s, rows in enumerate(slot_rows):
        W_base[s] = q_tgt[rows[0]]
    for _ in range(4):
        # Optimize C_bank[h, col] over all 128 values
        for h in range(4, H16):
            rows = bank_rows[h]
            if len(rows) == 0:
                continue
            wb = W_base[inv_slot[rows]]  # (m, 75)
            qt = q_tgt[rows]  # (m, 75)
            # cand[m, 75, 128] = wb ^ c
            cand = wb[:, :, None] ^ ALL_128[None, None, :]
            cost = COS_DIST[cand, qt[:, :, None]].sum(axis=0)  # (75, 128)
            C_bank[h] = np.argmin(cost, axis=1).astype(np.uint8)
        # Optimize W_base[s, col] over all 128 values
        for s, rows in enumerate(slot_rows):
            cb = C_bank[h_idx[rows]]  # (m, 75)
            qt = q_tgt[rows]
            cand = cb[:, :, None] ^ ALL_128[None, None, :]
            cost = COS_DIST[cand, qt[:, :, None]].sum(axis=0)
            W_base[s] = np.argmin(cost, axis=1).astype(np.uint8)
    return W_base, C_bank


def _target_xor_init_affine(q_tgt: np.ndarray, inv_slot: np.ndarray, h_idx: np.ndarray, n_own: int, H16: int, slot_rows, H_bits: np.ndarray):
    """Exact alternating coordinate minimization for W_base[pi(h),l] ^ (A*h) ~= q_tgt."""
    W_base = np.zeros((n_own, N - 1), dtype=np.uint8)
    A_mat = np.zeros((7, N - 1), dtype=np.uint8)
    for s, rows in enumerate(slot_rows):
        W_base[s] = q_tgt[rows[0]]
    row_hbits = H_bits[h_idx]  # (n_2b, 7)
    for _ in range(3):
        C_cur = _affine_masks(A_mat, H_bits)
        # Update each bit row b=0..6 of A_mat
        for b in range(7):
            rows = np.flatnonzero(row_hbits[:, b] == 1)
            if len(rows) == 0:
                continue
            # Remove current A_mat[b] from C_cur on these rows
            base_xor = W_base[inv_slot[rows]] ^ C_cur[h_idx[rows]] ^ A_mat[b][None, :]
            qt = q_tgt[rows]
            # Evaluate all 128 candidates in chunks of columns to keep memory tiny
            new_Ab = np.empty(N - 1, dtype=np.uint8)
            for c0 in range(0, N - 1, 15):
                c1 = min(N - 1, c0 + 15)
                cand = base_xor[:, c0:c1, None] ^ ALL_128[None, None, :]
                cost = COS_DIST[cand, qt[:, c0:c1, None]].sum(axis=0)
                new_Ab[c0:c1] = np.argmin(cost, axis=1).astype(np.uint8)
            # Update C_cur incrementally
            diff = A_mat[b] ^ new_Ab
            A_mat[b] = new_Ab
            C_cur[H_bits[:, b] == 1] ^= diff
        # Update W_base
        for s, rows in enumerate(slot_rows):
            cb = C_cur[h_idx[rows]]
            qt = q_tgt[rows]
            cand = cb[:, :, None] ^ ALL_128[None, None, :]
            cost = COS_DIST[cand, qt[:, :, None]].sum(axis=0)
            W_base[s] = np.argmin(cost, axis=1).astype(np.uint8)
    return W_base, A_mat


def _ortho_xor_init(q_tgt: np.ndarray, inv_slot: np.ndarray, h_idx: np.ndarray, n_own: int, H16: int, pi: np.ndarray, slot_rows, H_bits: np.ndarray, mode: str, seed: int):
    """Orthogonalizing MSB/sign/quadrant XOR mask init (bit 6, bit 5, bit 4, 0x7F)."""
    rng = np.random.default_rng(seed)
    W_base = np.zeros((n_own, N - 1), dtype=np.uint8)
    for s, rows in enumerate(slot_rows):
        W_base[s] = q_tgt[rows[0]]
    # Balanced high-impact XOR masks: 0, 64 (+pi), 32 (+-pi/2), 96 (-+pi/2), 16 (+-pi/4), 127 (~negate)
    palette = np.array([0, 64, 32, 96, 16, 48, 80, 127], dtype=np.uint8)
    if mode == "perbank":
        C_bank = np.zeros((H16, N - 1), dtype=np.uint8)
        seen = set()
        for h in range(4, H16):
            p = int(pi[h])
            if p not in seen:
                seen.add(p)
            else:
                C_bank[h] = rng.choice(palette, size=N - 1)
        return W_base, C_bank
    else:
        A_mat = np.zeros((7, N - 1), dtype=np.uint8)
        for b in range(7):
            A_mat[b] = rng.choice(palette, size=N - 1)
        # Re-optimize W_base for these orthogonalizing masks
        C_cur = _affine_masks(A_mat, H_bits)
        for s, rows in enumerate(slot_rows):
            cb = C_cur[h_idx[rows]]
            qt = q_tgt[rows]
            cand = cb[:, :, None] ^ ALL_128[None, None, :]
            cost = COS_DIST[cand, qt[:, :, None]].sum(axis=0)
            W_base[s] = np.argmin(cost, axis=1).astype(np.uint8)
        return W_base, A_mat


def _exact_quad_H_matrices(u: np.ndarray, w: np.ndarray):
    """Compute exact per-row 76x76 symmetric matrices H_i = unpack_sym(w_i @ g_r) for exact non-local flip scoring."""
    r, b, c = w.shape
    y = build_Y(u, w)
    a = y @ y.T
    f = y @ np.asarray(M_MMAP) if False else None  # avoid copy; use grad_u_w logic directly!
    val, gu, gw, hu, yy = grad_u_w(u, w)
    # Wait: compute g = (a @ y - y @ M) in small chunks
    from core116 import M_MMAP
    f = y @ M_MMAP
    f *= -1.0
    f += a @ y
    g = f.reshape(r, c, D)
    # Return (val, gu, hu, g) so we can unpack H_i on the fly per row or bank with minimal RAM!
    return val, gu, hu, g


def _delta_exact_rows(q_old: np.ndarray, q_new: np.ndarray, rows: np.ndarray, edges: np.ndarray, w_flat: np.ndarray, g: np.ndarray, b_size: int) -> float:
    """Exact linear-in-DeltaP objective change sum_i (u'_i^T H_i u'_i - u_i^T H_i u_i) for a set of rows."""
    u_old = decode_words(q_old, edges)
    u_new = decode_words(q_new, edges)
    dp = proj_P(u_new) - proj_P(u_old)  # (m, D)
    # For each row i, h_i = w_i @ g[r_i]
    r_ids = rows // b_size
    tot = 0.0
    for k, (ri, row_id) in enumerate(zip(r_ids, rows)):
        h_vec = w_flat[row_id] @ g[ri]  # (D,)
        tot += float(h_vec @ dp[k])
    return tot


def optimize_discrete_xor(
    shape_tag: str,
    K: int,
    mode: str,  # "affine" or "perbank"
    pi_mode: str = "mod",
    cycles: int = 4,
):
    t0 = time.perf_counter()
    u_1b, u_2b0, w0, _, edges, q_full0 = load_baseline(shape_tag)
    # For 24_63_24, also test starting from 24_63_24_7b's 7-bit table if much cleaner?
    # Wait: q_full0 for 24_63_24 is encode_words of continuous 24_63_24 on b2joint_3's tree.
    # Let's check its initial e2; if > 40 mHa, use 24_63_24_7b's q as warm target!
    r, b, c = w0.shape
    n_2b = r * b
    q_tgt = q_full0[N:].copy()
    if shape_tag == "24_63_24":
        e_chk = err_e2_mha(build_Y(decode_words(q_tgt, edges).reshape(r, b, N), w0))
        if e_chk > 40.0:
            _, _, w_7b, _, edges_7b, q_7b = load_baseline("24_63_24_7b")
            q_tgt = q_7b[N:].copy()
            edges = edges_7b
            w0 = w_7b.copy()

    h_idx, l_idx, H16, pi, own_slots, inv_slot, bank_rows, slot_rows, H_bits = _setup_banks(n_2b, K, pi_mode)
    # Apply balanced donor-bank ordering (exact chemistry isomorphism!) before modulation
    u_tgt_2b = decode_words(q_tgt, edges).reshape(r, b, N)
    _, w0_ord, order_2b, donor_bk, is_donor_bk = arrange_balanced_donors(u_tgt_2b, w0, K, pi)
    q_tgt = q_tgt[order_2b].copy()
    w0 = w0_ord.copy()
    n_own = len(own_slots)
    row_hbits = H_bits[h_idx]

    def build_q(Wb, P_mat):
        C_eff = P_mat if mode == "perbank" else _affine_masks(P_mat, H_bits)
        return Wb[inv_slot] ^ C_eff[h_idx]

    # Exact donor-preserving orthogonalizing XOR init:
    # For EVERY donor bank h, W_base[slot] ^ C_eff[h] == q_tgt[h] EXACTLY!
    def make_donor_exact_ortho(seed: int):
        rng = np.random.default_rng(seed)
        palette_top = np.array([0, 64, 32, 96, 16, 48, 80, 127], dtype=np.uint8)
        palette_deep = np.array([0, 64, 32, 96, 16, 8], dtype=np.uint8)
        if mode == "perbank":
            P_i = np.zeros((H16, N - 1), dtype=np.uint8)
            for h in range(4, H16):
                if not is_donor_bk[h]:
                    P_i[h, :35] = rng.choice(palette_top, size=35)
                    P_i[h, 35:] = rng.choice(palette_deep, size=N - 1 - 35)
            C_i = P_i
        else:
            P_i = np.zeros((7, N - 1), dtype=np.uint8)
            for bit in range(7):
                P_i[bit, :35] = rng.choice(palette_top, size=35)
                P_i[bit, 35:] = rng.choice(palette_deep, size=N - 1 - 35)
            C_i = _affine_masks(P_i, H_bits)
        Wb_i = np.zeros((n_own, N - 1), dtype=np.uint8)
        filled = np.zeros(n_own, dtype=bool)
        for i in range(n_2b):
            if is_donor_bk[h_idx[i]]:
                Wb_i[inv_slot[i]] = q_tgt[i] ^ C_i[h_idx[i]]
                filled[inv_slot[i]] = True
        for i in range(n_2b):
            if not filled[inv_slot[i]]:
                Wb_i[inv_slot[i]] = q_tgt[i] ^ C_i[h_idx[i]]
                filled[inv_slot[i]] = True
        return Wb_i, P_i

    # Compare donor-exact ortho init vs target-matched XOR init
    best_init = None
    for ik in ("donor_ortho", "target"):
        if ik == "donor_ortho":
            Wb_i, P_i = make_donor_exact_ortho(11600 + K + (0 if mode == "perbank" else 500))
        else:
            if mode == "perbank":
                Wb_i, P_i = _target_xor_init_perbank(q_tgt, inv_slot, h_idx, n_own, H16, bank_rows, slot_rows)
            else:
                Wb_i, P_i = _target_xor_init_affine(q_tgt, inv_slot, h_idx, n_own, H16, slot_rows, H_bits)
        qi = build_q(Wb_i, P_i)
        ui = decode_words(qi, edges).reshape(r, b, N)
        w_start = w0.copy()
        w_start.reshape(n_2b, c)[~is_donor_bk[h_idx]] = 0.0
        wi = cov_psd_sweeps(ui, w_start, sweeps=8)
        ei = err_e2_mha(build_Y(ui, wi))
        if best_init is None or ei < best_init[0]:
            best_init = (ei, ik, Wb_i, P_i, wi)

    e2_init, init_kind, W_base, P_mat, w = best_init
    curve = [e2_init]
    w_flat = w.reshape(n_2b, c)

    # Precomputed candidate XOR jumps: MSB/sign/quadrant + local small shifts
    JUMP_MASKS = np.array([64, 32, 96, 16, 48, 80, 112, 127, 8, 4, 2, 1], dtype=np.uint8)

    def local_tangent_step(Wb, Pm, w_cur, n_inner: int = 5):
        """Fast local multi-bit coordinate step on W_base and P_mat using exact Givens tangent."""
        scale = 0.85
        for _ in range(n_inner):
            q_cur = build_q(Wb, Pm)
            th = q_cur.astype(np.float64) * STEP_RAD
            u_flat, amp = decode_words(q_cur, edges, return_amp=True)
            uc = u_flat.reshape(r, b, N)
            val, gu, _, hu, _ = grad_u_w(uc, w_cur)
            e_cur = 2000.0 * math.sqrt(val)
            gt, ht = backprop_theta(th, edges, gu, amp, hu)  # (n_2b, 75), radians
            # Convert to step units (q steps of pi/64)
            gq = gt * STEP_RAD
            hq = ht * (STEP_RAD ** 2)

            # 1) Propose best 1-column update per donor slot s (evaluating ALL 128 values via local quadratic!)
            # Actually evaluate +/-1..+/-6 local integer moves via XOR on q_cur for each slot s
            Wb_prop = Wb.copy()
            C_eff = Pm if mode == "perbank" else _affine_masks(Pm, H_bits)
            slot_gains = np.zeros(n_own, dtype=np.float64)
            slot_best_col = np.zeros(n_own, dtype=np.int64)
            slot_best_val = np.zeros(n_own, dtype=np.uint8)

            # Evaluate candidate XOR masks + local +/-1,2,3 perturbations of W_base[s, col]
            # Vectorized over all 75 columns for each slot s
            for s, rows in enumerate(slot_rows):
                gs = gq[rows]  # (m, 75)
                hs = hq[rows]  # (m, 75)
                qs = q_cur[rows].astype(np.int64)  # (m, 75)
                # Candidate new W_base values: current ^ m for small & medium masks, plus current +- 1..4
                w0_s = Wb[s].astype(np.int64)  # (75,)
                cands = np.vstack([
                    (w0_s + d) & 127 for d in (-4, -3, -2, -1, 1, 2, 3, 4)
                ] + [
                    w0_s ^ int(m) for m in (1, 2, 4, 8, 16)
                ])  # (13, 75)
                cb = C_eff[h_idx[rows]].astype(np.int64)  # (m, 75)
                # q_new[k, m, 75] = cands[k, None, :] ^ cb[None, :, :]
                q_new = cands[:, None, :] ^ cb[None, :, :]
                dq = ((q_new - qs[None, :, :] + 64) & 127) - 64  # wrapped to [-64, 63]
                # Only trust quadratic model when |dq| <= 16
                gain = -(gs[None, :, :] * dq + 0.5 * hs[None, :, :] * (dq ** 2))
                gain = np.where(np.abs(dq) <= 16, gain, -1e9).sum(axis=1)  # (13, 75)
                best_k = np.argmax(gain, axis=0)  # (75,)
                col_gain = gain[best_k, np.arange(N - 1)]
                c_best = int(np.argmax(col_gain))
                if col_gain[c_best] > 0.0:
                    slot_gains[s] = float(col_gain[c_best])
                    slot_best_col[s] = c_best
                    slot_best_val[s] = np.uint8(cands[best_k[c_best], c_best])

            # Apply top fraction of improving slot moves with exact FP64 backtracking
            pos_s = np.flatnonzero(slot_gains > 1e-12)
            accepted_any = False
            if len(pos_s) > 0:
                ord_s = pos_s[np.argsort(-slot_gains[pos_s])]
                for frac in (1.0, 0.5, 0.25, 0.1, 0.03):
                    k_take = max(1, int(len(ord_s) * frac))
                    sel = ord_s[:k_take]
                    Wb_try = Wb.copy()
                    Wb_try[sel, slot_best_col[sel]] = slot_best_val[sel]
                    e_try = err_e2_mha(build_Y(decode_words(build_q(Wb_try, Pm), edges).reshape(r, b, N), w_cur))
                    if e_try < e_cur - 1e-6:
                        Wb = Wb_try
                        e_cur = e_try
                        accepted_any = True
                        break

            # 2) Propose local update on P_mat (C_h or A)
            q_cur = build_q(Wb, Pm)
            th = q_cur.astype(np.float64) * STEP_RAD
            u_flat, amp = decode_words(q_cur, edges, return_amp=True)
            uc = u_flat.reshape(r, b, N)
            val, gu, _, hu, _ = grad_u_w(uc, w_cur)
            e_cur = 2000.0 * math.sqrt(val)
            gt, ht = backprop_theta(th, edges, gu, amp, hu)
            gq = gt * STEP_RAD
            hq = ht * (STEP_RAD ** 2)

            if mode == "perbank":
                p_gains = np.zeros(H16, dtype=np.float64)
                p_bcol = np.zeros(H16, dtype=np.int64)
                p_bval = np.zeros(H16, dtype=np.uint8)
                for h in range(4, H16):
                    rows = bank_rows[h]
                    if len(rows) == 0:
                        continue
                    gs = gq[rows]
                    hs = hq[rows]
                    qs = q_cur[rows].astype(np.int64)
                    c0 = Pm[h].astype(np.int64)
                    wb = Wb[inv_slot[rows]].astype(np.int64)
                    cands = np.vstack([
                        (c0 + d) & 127 for d in (-4, -3, -2, -1, 1, 2, 3, 4)
                    ] + [
                        c0 ^ int(m) for m in (1, 2, 4, 8, 16)
                    ])
                    q_new = wb[None, :, :] ^ cands[:, None, :]
                    dq = ((q_new - qs[None, :, :] + 64) & 127) - 64
                    gain = -(gs[None, :, :] * dq + 0.5 * hs[None, :, :] * (dq ** 2))
                    gain = np.where(np.abs(dq) <= 16, gain, -1e9).sum(axis=1)
                    best_k = np.argmax(gain, axis=0)
                    col_gain = gain[best_k, np.arange(N - 1)]
                    c_best = int(np.argmax(col_gain))
                    if col_gain[c_best] > 0.0:
                        p_gains[h] = float(col_gain[c_best])
                        p_bcol[h] = c_best
                        p_bval[h] = np.uint8(cands[best_k[c_best], c_best])
                pos_h = np.flatnonzero(p_gains > 1e-12)
                if len(pos_h) > 0:
                    ord_h = pos_h[np.argsort(-p_gains[pos_h])]
                    for frac in (1.0, 0.5, 0.25, 0.1):
                        k_take = max(1, int(len(ord_h) * frac))
                        sel = ord_h[:k_take]
                        Pm_try = Pm.copy()
                        Pm_try[sel, p_bcol[sel]] = p_bval[sel]
                        e_try = err_e2_mha(build_Y(decode_words(build_q(Wb, Pm_try), edges).reshape(r, b, N), w_cur))
                        if e_try < e_cur - 1e-6:
                            Pm = Pm_try
                            e_cur = e_try
                            accepted_any = True
                            break
            else:
                # Affine A_mat (7 x 75): test XOR masks (1,2,4,8,16) on each (b, col)
                for b_bit in range(7):
                    rows = np.flatnonzero(row_hbits[:, b_bit] == 1)
                    if len(rows) == 0:
                        continue
                    gs = gq[rows]
                    hs = hq[rows]
                    qs = q_cur[rows].astype(np.int64)
                    masks_l = np.array([1, 2, 4, 8, 16], dtype=np.int64)
                    q_new = qs[None, :, :] ^ masks_l[:, None, None]
                    dq = ((q_new - qs[None, :, :] + 64) & 127) - 64
                    gain = -(gs[None, :, :] * dq + 0.5 * hs[None, :, :] * (dq ** 2))
                    gain = np.where(np.abs(dq) <= 16, gain, -1e9).sum(axis=1)  # (5, 75)
                    best_k = np.argmax(gain, axis=0)
                    col_gain = gain[best_k, np.arange(N - 1)]
                    pos_c = np.flatnonzero(col_gain > 1e-12)
                    if len(pos_c) > 0:
                        ord_c = pos_c[np.argsort(-col_gain[pos_c])]
                        for k_take in (min(6, len(ord_c)), min(2, len(ord_c)), 1):
                            sel = ord_c[:k_take]
                            Pm_try = Pm.copy()
                            Pm_try[b_bit, sel] ^= masks_l[best_k[sel]].astype(np.uint8)
                            e_try = err_e2_mha(build_Y(decode_words(build_q(Wb, Pm_try), edges).reshape(r, b, N), w_cur))
                            if e_try < e_cur - 1e-6:
                                Pm = Pm_try
                                e_cur = e_try
                                accepted_any = True
                                break
            if not accepted_any:
                scale *= 0.5
                if scale < 0.2:
                    break
        return Wb, Pm

    def nonlocal_msb_flip_step(Wb, Pm, w_cur):
        """Fast exact non-local MSB/sign/quadrant flip search (q ^ {64, 32, 96, 127}) on top 15 Givens edges.
        Uses exact quadratic form u'^T H_i u' - u^T H_i u (50x faster than full proj_P!).
        """
        q_cur = build_q(Wb, Pm)
        uc = decode_words(q_cur, edges).reshape(r, b, N)
        val, gu, hu, g = _exact_quad_H_matrices(uc, w_cur)
        e_cur = 2000.0 * math.sqrt(val)
        # Precompute exact per-row 76x76 symmetric matrix H_i = unpack_sym(w_i @ g[r_i]) -> ~65 MB max
        H_mat = np.empty((n_2b, N, N), dtype=np.float64)
        for ri in range(r):
            H_mat[ri * b : (ri + 1) * b] = unpack_sym(w_cur[ri] @ g[ri])
        u_old_all = uc.reshape(n_2b, N)
        e_old_row = np.einsum("ip,ipq,iq->i", u_old_all, H_mat, u_old_all)
        top_cols = list(range(15))
        msb_masks = (64, 32, 96, 127)
        if mode == "affine":
            best_moves = []
            for b_bit in range(7):
                rows = np.flatnonzero(row_hbits[:, b_bit] == 1)
                if len(rows) == 0:
                    continue
                H_sub = H_mat[rows]
                e0_sub = float(e_old_row[rows].sum())
                q_sub = q_cur[rows]
                for col in top_cols:
                    for m in msb_masks:
                        q_try = q_sub.copy()
                        q_try[:, col] ^= m
                        u_try = decode_words(q_try, edges)
                        e1_sub = float(np.einsum("ip,ipq,iq->", u_try, H_sub, u_try))
                        dE = e1_sub - e0_sub
                        if dE < -1e-9:
                            best_moves.append((dE, b_bit, col, m))
            del H_mat
            best_moves.sort(key=lambda x: x[0])
            used_bc = set()
            for _, b_bit, col, m in best_moves[:15]:
                if (b_bit, col) in used_bc:
                    continue
                Pm_try = Pm.copy()
                Pm_try[b_bit, col] ^= m
                e_try = err_e2_mha(build_Y(decode_words(build_q(Wb, Pm_try), edges).reshape(r, b, N), w_cur))
                if e_try < e_cur - 1e-6:
                    Pm = Pm_try
                    e_cur = e_try
                    used_bc.add((b_bit, col))
        else:
            cand_bank = []
            for h in range(4, H16):
                rows = bank_rows[h]
                if len(rows) == 0:
                    continue
                H_sub = H_mat[rows]
                e0_sub = float(e_old_row[rows].sum())
                q_sub = q_cur[rows]
                best_h = (0.0, -1, 0)
                for col in top_cols:
                    for m in msb_masks:
                        q_try = q_sub.copy()
                        q_try[:, col] ^= m
                        u_try = decode_words(q_try, edges)
                        dE = float(np.einsum("ip,ipq,iq->", u_try, H_sub, u_try)) - e0_sub
                        if dE < best_h[0]:
                            best_h = (dE, col, m)
                if best_h[1] >= 0:
                    cand_bank.append((best_h[0], h, best_h[1], best_h[2]))
            del H_mat
            cand_bank.sort(key=lambda x: x[0])
            if cand_bank:
                for frac in (0.5, 0.25, 0.1, 0.04):
                    k_take = max(1, int(len(cand_bank) * frac))
                    Pm_try = Pm.copy()
                    for _, h, col, m in cand_bank[:k_take]:
                        Pm_try[h, col] ^= m
                    e_try = err_e2_mha(build_Y(decode_words(build_q(Wb, Pm_try), edges).reshape(r, b, N), w_cur))
                    if e_try < e_cur - 1e-6:
                        Pm = Pm_try
                        e_cur = e_try
                        break
        return Wb, Pm

    for cyc in range(cycles):
        W_base, P_mat = nonlocal_msb_flip_step(W_base, P_mat, w)
        W_base, P_mat = local_tangent_step(W_base, P_mat, w, n_inner=5)
        u = decode_words(build_q(W_base, P_mat), edges).reshape(r, b, N)
        w = cov_psd_sweeps(u, w, sweeps=8)
        curve.append(err_e2_mha(build_Y(u, w)))

    q_final_2b = build_q(W_base, P_mat)
    u_final = decode_words(q_final_2b, edges).reshape(r, b, N)
    w = cov_psd_sweeps(u_final, w, sweeps=10)
    met, o = eval_metrics(u_final, w, u_1b)
    r_all, r_rc, rk = relax_psd_span(u_final, r * c)

    # Assemble full A x 75 table preserving exact 76 one-body words
    q_full = np.vstack([q_full0[:N], q_final_2b])
    n_distinct_words = int(len(np.unique(q_final_2b, axis=0)))
    b6_eq_b5 = bool(np.all((q_final_2b >> 6) == ((q_final_2b >> 5) & 1)))

    art_name = f"disc_{shape_tag}_K{K}_{mode}_{pi_mode}.npz"
    np.savez(
        WORK_DIR / art_name,
        angle_words=q_full,
        tree_edges=edges,
        W_base=W_base,
        P_mat=P_mat,
        W=w,
        o=o,
        pi=pi,
    )

    rec = dict(
        experiment="1a_affine_7b" if mode == "affine" else "1b_perbank_7b",
        mode=mode,
        shape=shape_tag,
        K=K,
        pi_mode=pi_mode,
        init_kind=init_kind,
        distinct_2b_words=n_distinct_words,
        bit6_eq_bit5=b6_eq_b5,
        e2_init_mha=round(e2_init, 6),
        e2_mha=round(met["e2_mha"], 6),
        e1_mha=round(met["e1_mha"], 6),
        lambda_eff=met["lambda_eff"],
        relax_all_mha=round(r_all, 6),
        relax_rc_mha=round(r_rc, 6),
        proj_rank=rk,
        curve=[round(x, 4) for x in curve],
        artifact=art_name,
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 1),
    )
    print(json.dumps(rec), flush=True)
    with open(LOG_PATH, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
    return rec


def main():
    done = set()
    if LOG_PATH.exists():
        for line in LOG_PATH.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                done.add((d["shape"], d["K"], d["mode"], d["pi_mode"]))

    for shape_tag in ("15_95_29", "24_63_24"):
        for K in (64, 48, 32, 74):
            for mode, pi_mode in (
                ("affine", "mod"),
                ("affine", "twist"),
                ("perbank", "mod"),
            ):
                if (shape_tag, K, mode, pi_mode) not in done:
                    optimize_discrete_xor(shape_tag, K, mode=mode, pi_mode=pi_mode, cycles=4)


if __name__ == "__main__":
    main()
