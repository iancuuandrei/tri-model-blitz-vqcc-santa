# SPDX-License-Identifier: Apache-2.0
"""Near-Miss 2 Live Forensic Audit & CPU Repair (Door A):
  Instead of Door A's frozen stiffness mask on #98, start from #106 15_95_29_margin.npz (19.256 mHa)
  and run Iterative Exact-Schur Bit-Flip GF(2) Reduction:
    - Attack 2A: Iterative exact-Schur GF(2) mixed-rank reduction (both 3|8 M8 and 4|7 M16, r = 30 -> 16)
    - Attack 2B: Exact min-plus XOR convolution ANF {9, 11, 13} killing on B14 (and B13+B14), plus on 15_95_29_compressed B14!
    - Attack 2C: High-bank elimination audit (exact cost of dropping 1..5 M16 high banks on B14)
  Followed by exact conditional PSD W refit, 1-body polish, REAL compiler (#112 / #103) + native Windows Kickmix 64-shot verification!
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from chem_core import (
    D,
    N,
    PAIR_SCALE,
    SRC_103,
    SRC_106,
    SRC_112,
    TRIL_I,
    TRIL_J,
    WS_ROOT,
    build_Y,
    check_rss_cap,
    dm,
    eval_angle_words,
    eval_e2_tiled,
    get_M,
    get_ctx,
    load_table,
    mixed_rank_and_anf,
    normalize_rows,
    one_body_curvature,
    peak_rss_bytes,
    refit_W_cpu,
    replay_official_low_rss,
    rotate_copies,
    save_physical_npz,
    schur_curvature_all,
    tiled_matmul_M,
    unpack_sym,
)

import subprocess


def compute_exact_word_costs_batch(
    q: np.ndarray,
    edges: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    batch_k: int,
    gamma_1b: float = 1.5,
) -> np.ndarray:
    """Compute exact linearized+rank1 single-word cost table cost[A, 5, 64] (in mHa^2)
    for replacing q[a, 5*batch_k + lane] with any of the 64 gauge-preserving 7-bit words!

    Preserves bit6 ^ bit5 = orig_parity[a, lane] (for #106, bit6 == bit5).
    Uses exact rank-1 projector delta (with Schur W-elimination scaling for ranking) for 2-body rows,
    and exact matched-eigenvalue 1-body delta for rows 0..75!
    """
    A = len(q)
    R, B, C = w.shape
    u_all = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
    u1, u2 = dm.split_u_vectors(u_all, w)

    # Precompute Schur curvature (2-body) and exact 1-body curvature (Ha^2 / tick^2 -> mHa^2 / tick^2)
    H_2b = schur_curvature_all(q, edges, w) * 1e6  # (R*B, 75) mHa^2 / tick^2
    H_1b = one_body_curvature(q, edges, u2, w, o) * 1e6  # (76, 75) mHa^2 / tick^2

    # Also compute exact 1st-order gradient on B14 via Ea so asymmetric moves (+/-) are priced accurately!
    Y = build_Y(u2, w)
    Y_r = Y.reshape(R, C, D)
    A_rows = np.empty((R * B, D), dtype=np.float64)
    for r in range(R):
        A_rows[r * B : (r + 1) * B] = w[r] @ Y_r[r]
    Ea = np.empty_like(A_rows)
    for s in range(0, R * B, 128):
        blk = A_rows[s : s + 128]
        Ea[s : s + 128] = (blk @ Y.T) @ Y - tiled_matmul_M(blk)

    # Exact forward tangent for columns 5*batch_k .. 5*batch_k+4 ONLY
    cols = [5 * batch_k + j for j in range(5)]
    theta2 = q[N:].astype(np.float64) * (np.pi / 64.0)
    U_fwd = np.zeros((R * B, N), dtype=np.float64)
    U_fwd[:, 0] = 1.0
    D_sel = np.zeros((R * B, 5, N), dtype=np.float64)
    for k, (p, c) in enumerate(edges):
        cs = np.cos(theta2[:, k])
        sn = np.sin(theta2[:, k])
        up = U_fwd[:, p].copy()
        uc = U_fwd[:, c].copy()
        U_fwd[:, p] = cs * up - sn * uc
        U_fwd[:, c] = sn * up + cs * uc
        # Propagate any already-tracked columns
        for idx_c, col_k in enumerate(cols):
            if col_k < k:
                dp = D_sel[:, idx_c, p].copy()
                dc = D_sel[:, idx_c, c].copy()
                D_sel[:, idx_c, p] = cs * dp - sn * dc
                D_sel[:, idx_c, c] = sn * dp + cs * dc
            elif col_k == k:
                D_sel[:, idx_c, p] = -sn * up - cs * uc
                D_sel[:, idx_c, c] = cs * up - sn * uc

    u2_flat = u2.reshape(R * B, N)
    grad_u = np.empty((R * B, N), dtype=np.float64)
    for s in range(0, R * B, 128):
        sl = slice(s, s + 128)
        E_mat = unpack_sym(Ea[sl])
        grad_u[sl] = 8.0 * np.einsum("bij,bj->bi", E_mat, u2_flat[sl])
    # g_tick in mHa^2 / tick
    g_tick_2b = np.einsum("bi,bji->bj", grad_u, D_sel) * (np.pi / 64.0) * 1e6  # (R*B, 5)
    del A_rows, Ea, D_sel, U_fwd

    # Build cost table: cost[a, lane, val6] where val6 in 0..63 maps to 7-bit word preserving parity g
    q_b = q[:, cols]
    g_b = ((q_b >> 6) ^ ((q_b >> 5) & 1)).astype(np.int32)
    vals6 = np.arange(64, dtype=np.int32)
    # Signed modular coordinate for val6 given parity g:
    # word7 = val6 | (((val6 >> 5) ^ g) << 6)
    # Wait: if g == 0, val6 in 0..31 -> 0..31, val6 in 32..63 -> 96..127 (which is -32..-1 mod 128!)
    # If g == 1, val6 in 0..31 -> 64..95 (which is 64 + (0..31)), val6 in 32..63 -> 32..63 (which is 64 + (-32..-1))!
    # In BOTH cases, signed offset from center is s(val6) = ((val6 + 32) % 64) - 32, and tick diff = s(val6) - s(q_b & 63)!
    s_cur = ((q_b.astype(np.int32) & 63) + 32) % 64 - 32  # (A, 5)
    s_cand = ((vals6 + 32) % 64) - 32  # (64,)
    dt = s_cand[None, None, :] - s_cur[:, :, None]  # (A, 5, 64)

    costs = np.empty((A, 5, 64), dtype=np.float64)
    # 1-body rows: exact quadratic model (nonnegative)
    costs[:N] = gamma_1b * H_1b[:, cols][:, :, None] * (dt[:N].astype(np.float64) ** 2)
    # 2-body rows: Schur curvature quadratic + clamped 1st-order gradient (floor at 0 for stability)
    h2_b = H_2b[:, cols]  # (R*B, 5)
    quad_2b = h2_b[:, :, None] * (dt[N:].astype(np.float64) ** 2) + g_tick_2b[:, :, None] * dt[N:].astype(np.float64)
    # Prevent large negative extrapolation far from 0; keep true 0 at dt=0
    costs[N:] = np.maximum(quad_2b, 0.25 * h2_b[:, :, None] * (dt[N:].astype(np.float64) ** 2))
    # Exact 0 at original value
    for a in range(A):
        for j in range(5):
            costs[a, j, int(q_b[a, j]) & 63] = 0.0
    return costs


def polish_1body_rows(
    q: np.ndarray,
    edges: np.ndarray,
    u2: np.ndarray,
    w: np.ndarray,
    o: np.ndarray,
    free_cols: np.ndarray,
) -> np.ndarray:
    """Vectorized exact 1-body coordinate descent on rows 0..75 (100x faster than scalar loop!)."""
    q_out = q.copy()
    ctx = get_ctx()
    Y = build_Y(u2, w)
    h1_prime = ctx["base"] - unpack_sym(o.ravel() @ Y)
    ev, V = np.linalg.eigh(h1_prime)
    u1 = normalize_rows(dm.reconstruct_u_vectors(q_out[:N].astype(np.float64) / 64.0, edges))
    ri, ci = linear_sum_assignment(-np.abs(u1 @ V))
    matched_ev = np.empty(N, dtype=np.float64)
    matched_ev[ri] = ev[ci]
    H1_rec = np.einsum("j,jp,jq->pq", matched_ev, u1, u1, optimize=True)
    R1 = H1_rec - h1_prime
    car = ((q_out[:N] >> 6) ^ ((q_out[:N] >> 5) & 1)).astype(np.int32)

    for _ in range(3):
        changed = 0
        for i in range(N):
            lam_i = matched_ev[i]
            if abs(lam_i) < 1e-8:
                continue
            qi = q_out[i]
            ui = u1[i]
            R_minus = R1 - lam_i * np.outer(ui, ui)
            cur_val = 2.0 * lam_i * float(ui @ (R_minus @ ui))
            # Build ALL valid +-1 candidate rows for row i in ONE vectorized batch!
            cand_k = []
            cand_w = []
            for k in free_cols:
                ow = int(qi[k])
                cb = int(car[i, k])
                for step in (-1, 1):
                    nw = (ow + step) % 128
                    if ((nw >> 6) ^ ((nw >> 5) & 1)) == cb:
                        cand_k.append(int(k))
                        cand_w.append(nw)
            if not cand_k:
                continue
            Q_batch = np.repeat(qi[None, :], len(cand_k), axis=0)
            Q_batch[np.arange(len(cand_k)), cand_k] = cand_w
            V_batch = normalize_rows(dm.reconstruct_u_vectors(Q_batch.astype(np.float64) / 64.0, edges))
            # Vectorized quadratic form: 2 * lam_i * sum_pq v_p R_minus_pq v_q
            vals = 2.0 * lam_i * np.einsum("mp,pq,mq->m", V_batch, R_minus, V_batch)
            best_idx = int(np.argmin(vals))
            if float(vals[best_idx]) < cur_val - 1e-13:
                q_out[i, cand_k[best_idx]] = cand_w[best_idx]
                u1[i] = V_batch[best_idx]
                R1 = R_minus + lam_i * np.outer(u1[i], u1[i])
                changed += 1
        if changed == 0:
            break
    return q_out


def refit_and_eval(q: np.ndarray, edges: np.ndarray, w_base: np.ndarray, o_base: np.ndarray, free_1b_cols: np.ndarray) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Exact conditional PSD W refit + copy rotation + fast 1-body polish (only if e2 < 25 mHa)."""
    u_all = normalize_rows(dm.reconstruct_u_vectors(q.astype(np.float64) / 64.0, edges))
    _, u2 = dm.split_u_vectors(u_all, w_base)
    w_full = refit_W_cpu(u2, w_base, sweeps=6, eps=1e-12, align_ref=True)

    best_m = eval_angle_words(q, edges, w_base, o_base)
    best_q, best_w, best_o = q.copy(), w_base.copy(), o_base.copy()
    for alpha in (1.0, 0.7, 0.4):
        wt = (1.0 - alpha) * w_base + alpha * w_full
        wt, ot = rotate_copies(wt, o_base, n=80)
        mt = eval_angle_words(q, edges, wt, ot)
        if mt["e2_mHa"] < best_m["e2_mHa"] and mt["lambda_eff"] < 46.995:
            best_m, best_q, best_w, best_o = mt, q.copy(), wt, ot
    # Polish 1-body rows ONCE on the winning W if e2 is near passing!
    if best_m["e2_mHa"] < 24.0:
        qt = polish_1body_rows(best_q, edges, u2, best_w, best_o, free_1b_cols)
        mt = eval_angle_words(qt, edges, best_w, best_o)
        if mt["e1_mHa"] < best_m["e1_mHa"]:
            best_m, best_q = mt, qt
    return best_m, best_q, best_w, best_o


# ============================================================================
# ATTACK 2A: Iterative Exact-Schur Bit-Flip GF(2) Mixed-Rank Reduction (M8 & M16)
# ============================================================================

def fit_separable_parity(parity_vec: np.ndarray, flip_cost: np.ndarray, M: int) -> tuple[np.ndarray, float]:
    """Find f_hi[H] ^ f_lo[M] minimizing sum_{a: p[a] != f_hi[a//M]^f_lo[a%M]} flip_cost[a]."""
    A = len(parity_vec)
    H = (A + M - 1) // M
    p = np.zeros(H * M, dtype=np.uint8)
    w = np.zeros(H * M, dtype=np.float64)
    p[:A] = parity_vec
    w[:A] = flip_cost
    p2 = p.reshape(H, M)
    w2 = w.reshape(H, M)

    best_total = math.inf
    best_target = None
    # Multi-start alternating weighted majority vote (init lo=0, init lo=bank0, and 4 random starts)
    rng = np.random.default_rng(118 + M)
    inits = [np.zeros(M, dtype=np.uint8), p2[0].copy()] + [rng.integers(0, 2, size=M, dtype=np.uint8) for _ in range(4)]
    for lo0 in inits:
        lo = lo0.copy()
        hi = np.zeros(H, dtype=np.uint8)
        for _ in range(10):
            # Best hi given lo
            mismatch = (p2 ^ lo[None, :]).astype(np.float64)
            # Cost if hi[h]=0 is sum(w*mismatch), if hi[h]=1 is sum(w*(1-mismatch))
            hi_new = (np.sum(w2 * (2.0 * mismatch - 1.0), axis=1) > 0).astype(np.uint8)
            mismatch2 = (p2 ^ hi_new[:, None]).astype(np.float64)
            lo_new = (np.sum(w2 * (2.0 * mismatch2 - 1.0), axis=0) > 0).astype(np.uint8)
            if np.array_equal(hi_new, hi) and np.array_equal(lo_new, lo):
                break
            hi, lo = hi_new, lo_new
        tgt = (hi[:, None] ^ lo[None, :]).ravel()[:A]
        tot = float(np.sum(flip_cost[tgt != parity_vec]))
        if tot < best_total:
            best_total = tot
            best_target = tgt
    assert best_target is not None
    return best_target, best_total


def attack_2a_rank_reduction(
    q_init: np.ndarray,
    edges: np.ndarray,
    w_init: np.ndarray,
    o_init: np.ndarray,
    M_split: int = 8,
    batch_k: int = 14,
    max_drops: int = 14,
    e2_stop: float = 19.95,
) -> dict:
    """Iteratively drop mixed GF(2) rank of B14 (M=8 or M=16) via exact-Schur cheapest parity check."""
    print(f"\n  --- Attack 2A: Iterative Schur GF(2) Rank Reduction (M={M_split}, batch B{batch_k}) ---", flush=True)
    q = q_init.copy()
    w = w_init.copy()
    o = o_init.copy()
    A = len(q)
    cols = [5 * batch_k + j for j in range(5)]
    free_1b_cols = np.arange(0, 5 * (batch_k - 1), dtype=int)

    prev = q[:, 5 * (batch_k - 1) : 5 * batch_k].copy()
    g_post = ((q[:, cols] >> 6) ^ ((q[:, cols] >> 5) & 1)).astype(np.uint8)

    # Track imposed parity checks (vectors in GF(2)^30) so each new check is independent!
    checks: list[int] = []
    check_basis: dict[int, int] = {}

    def is_independent(mask: int) -> bool:
        v = mask
        while v:
            b = v.bit_length() - 1
            if b not in check_basis:
                return True
            v ^= check_basis[b]
        return False

    def add_check(mask: int):
        checks.append(mask)
        v = mask
        while v:
            b = v.bit_length() - 1
            if b not in check_basis:
                check_basis[b] = v
                return
            v ^= check_basis[b]

    # Build candidate check pool: all 30 single bits + all C(15,2) pairs of bits {0,1,2} across 5 lanes!
    cand_masks = [1 << j for j in range(30)]
    low_bits = [lane * 6 + b for lane in range(5) for b in (0, 1, 2)]
    for i1 in range(len(low_bits)):
        for i2 in range(i1 + 1, len(low_bits)):
            cand_masks.append((1 << low_bits[i1]) | (1 << low_bits[i2]))

    m0 = eval_angle_words(q, edges, w, o)
    st0 = mixed_rank_and_anf(q, batch_k)
    steps = [{"drop": 0, "ranks": st0, "metrics": m0, "bits_flipped": 0}]
    best_pass = (0, st0, m0, q.copy(), w.copy(), o.copy())

    # Single-bit flip costs for current state
    costs = compute_exact_word_costs_batch(q, edges, w, o, batch_k, gamma_1b=2.0)

    for drop in range(1, max_drops + 1):
        # Refresh exact costs every 2 drops
        if drop > 1 and drop % 2 == 1:
            costs = compute_exact_word_costs_batch(q, edges, w, o, batch_k, gamma_1b=2.0)

        post6 = (q[:, cols] & 63).astype(np.uint8)
        delta6 = (prev & 63) ^ post6  # (A, 5)
        bits30 = np.unpackbits(delta6[..., None], axis=-1, bitorder="little")[:, :, :6].reshape(A, 30)

        # Compute exact single-bit flip cost for each of the 30 bits at each address:
        # IMPORTANT: only allow flipping bits NOT already locked by a previous single-bit check!
        # Even better: when checking a single bit j, flipping bit j preserves all other bits!
        # For a general check mask c, we only allow flipping a bit j in supp(c) that doesn't violate ANY prior check!
        locked_bits = set()
        for cm in checks:
            for b in range(30):
                if (cm >> b) & 1:
                    locked_bits.add(b)

        bit_flip_cost = np.full((A, 30), 1e18, dtype=np.float64)
        for lane in range(5):
            cur_v = post6[:, lane]
            for b in range(6):
                j = lane * 6 + b
                if j in locked_bits:
                    continue
                flipped_v = cur_v ^ np.uint8(1 << b)
                bit_flip_cost[:, j] = costs[np.arange(A), lane, flipped_v]

        # Score all independent candidate masks that have at least one unlocked bit in their support
        best_choice = None
        for cm in cand_masks:
            if not is_independent(cm):
                continue
            supp = [j for j in range(30) if (cm >> j) & 1]
            free_supp = [j for j in supp if j not in locked_bits]
            if not free_supp:
                continue
            # Parity vector for this check
            par = np.zeros(A, dtype=np.uint8)
            for j in supp:
                par ^= bits30[:, j]
            # Minimum flip cost at each address among free_supp
            fc = np.min(bit_flip_cost[:, free_supp], axis=1)
            tgt, est_cost = fit_separable_parity(par, fc, M_split)
            if best_choice is None or est_cost < best_choice[0]:
                best_choice = (est_cost, cm, free_supp, par, tgt)

        if best_choice is None:
            break

        est_cost, cm, free_supp, par, tgt = best_choice
        # Apply minimal bit flips at mismatching addresses
        mism = np.flatnonzero(par != tgt)
        q_try = q.copy()
        for a in mism:
            # Choose cheapest bit in free_supp
            j_best = min(free_supp, key=lambda j: float(bit_flip_cost[a, j]))
            lane, bit = divmod(j_best, 6)
            v_new = int(post6[a, lane]) ^ (1 << bit)
            w7 = v_new | (((v_new >> 5) ^ int(g_post[a, lane])) << 6)
            q_try[a, cols[lane]] = np.uint8(w7)

        add_check(cm)
        # Refit W + 1-body polish
        m_ref, q_ref, w_ref, o_ref = refit_and_eval(q_try, edges, w, o, free_1b_cols)
        st = mixed_rank_and_anf(q_ref, batch_k)
        supp_str = [(j // 6, j % 6) for j in range(30) if (cm >> j) & 1]
        print(
            f"    Drop {drop:2d} check={supp_str} flips={len(mism):3d} (est={est_cost:.2f} mHa^2) -> "
            f"rM8={st['rank_M8']:2d} rM16={st['rank_M16']:2d} | "
            f"e1={m_ref['e1_mHa']:.4f} e2={m_ref['e2_mHa']:.4f} lam={m_ref['lambda_eff']:.5f} green={m_ref['all_green']}",
            flush=True,
        )
        steps.append({
            "drop": drop,
            "check_bits": supp_str,
            "bits_flipped": int(len(mism)),
            "est_cost_mHa2": float(est_cost),
            "ranks": st,
            "metrics": m_ref,
        })
        q, w, o = q_ref, w_ref, o_ref
        if m_ref["e2_mHa"] <= 20.0 and m_ref["e1_mHa"] <= 20.0 and m_ref["lambda_eff"] < 47.0:
            best_pass = (drop, st, m_ref, q.copy(), w.copy(), o.copy())
        if m_ref["e2_mHa"] > e2_stop + 0.5:
            break

    return {
        "M_split": M_split,
        "batch_k": batch_k,
        "steps": steps,
        "best_all_green_drop": best_pass[0],
        "best_all_green_ranks": best_pass[1],
        "best_all_green_metrics": best_pass[2],
        "best_state": (best_pass[3], best_pass[4], best_pass[5]),
    }


# ============================================================================
# ATTACK 2B: Exact Min-Plus XOR Convolution ANF {9, 11, 13} Killing on M=16
# ============================================================================

def min_plus_xor_4(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray) -> tuple[int, int, int, int, float]:
    """Exact global minimum of c0[x0] + c1[x1] + c2[x2] + c3[x3] s.t. x0 ^ x1 ^ x2 ^ x3 == 0 (all in 0..63)."""
    idx = np.arange(64, dtype=np.int32)
    xor_tab = idx[:, None] ^ idx[None, :]  # (64, 64)

    # First pair: p01[z] = min_{x0} (c0[x0] + c1[x0 ^ z])
    mat01 = c0[:, None] + c1[xor_tab]  # (64, 64) where [x0, z]
    arg01 = np.argmin(mat01, axis=0)
    p01 = mat01[arg01, idx]

    # Second pair: p23[z] = min_{x2} (c2[x2] + c3[x2 ^ z])
    mat23 = c2[:, None] + c3[xor_tab]
    arg23 = np.argmin(mat23, axis=0)
    p23 = mat23[arg23, idx]

    # Combine with z01 == z23 so total XOR == 0!
    tot = p01 + p23
    z_best = int(np.argmin(tot))
    x0 = int(arg01[z_best])
    x1 = x0 ^ z_best
    x2 = int(arg23[z_best])
    x3 = x2 ^ z_best
    return x0, x1, x2, x3, float(tot[z_best])


def attack_2b_kill_anf_9_11_13(
    label: str,
    q_init: np.ndarray,
    edges: np.ndarray,
    w_init: np.ndarray,
    o_init: np.ndarray,
    batch_k: int = 14,
) -> dict:
    """Globally optimal per-(bank, lane) min-plus XOR convolution to zero ANF masks {9, 11, 13} on M=16."""
    print(f"\n  --- Attack 2B ({label}): Exact Min-Plus XOR ANF {{9,11,13}} Kill on B{batch_k} ---", flush=True)
    q = q_init.copy()
    w = w_init.copy()
    o = o_init.copy()
    A = len(q)
    cols = [5 * batch_k + j for j in range(5)]
    free_1b_cols = np.arange(0, 5 * (batch_k - 1), dtype=int)

    prev = q[:, 5 * (batch_k - 1) : 5 * batch_k].copy()
    post = q[:, cols].copy()
    g_post = ((post >> 6) ^ ((post >> 5) & 1)).astype(np.uint8)
    m0 = eval_angle_words(q, edges, w, o)
    st0 = mixed_rank_and_anf(q, batch_k)

    # Compute exact single-word costs[A, 5, 64] indexed by post6 value
    costs = compute_exact_word_costs_batch(q, edges, w, o, batch_k, gamma_1b=2.0)

    # Convert cost table to be indexed by delta6 = (prev & 63) ^ post6!
    H16_full = A // 16
    q_new = q.copy()
    total_est = 0.0
    words_changed = 0
    quads = ([0, 1, 8, 9], [2, 3, 10, 11], [4, 5, 12, 13])

    for h in range(H16_full):
        base_a = h * 16
        for lane in range(5):
            for grp in quads:
                rows = [base_a + l for l in grp]
                # c_delta[t, d] = costs[rows[t], lane, (prev[rows[t], lane] & 63) ^ d]
                c_d = []
                for a in rows:
                    p6 = int(prev[a, lane]) & 63
                    c_arr = costs[a, lane, np.arange(64) ^ p6]
                    c_d.append(c_arr)
                d0, d1, d2, d3, opt_cost = min_plus_xor_4(c_d[0], c_d[1], c_d[2], c_d[3])
                total_est += opt_cost
                for a, d_val in zip(rows, (d0, d1, d2, d3)):
                    v_new = (int(prev[a, lane]) & 63) ^ d_val
                    w7 = v_new | (((v_new >> 5) ^ int(g_post[a, lane])) << 6)
                    if int(q_new[a, cols[lane]]) != w7:
                        words_changed += 1
                    q_new[a, cols[lane]] = np.uint8(w7)

    # Also handle partial final bank (e.g. A=1501 -> h=93 has 13 rows 0..12, so quads {0,1,8,9} and {2,3,10,11} are in-bounds!)
    rem = A - H16_full * 16
    if rem > 0:
        base_a = H16_full * 16
        for lane in range(5):
            for grp in quads:
                if max(grp) >= rem:
                    continue
                rows = [base_a + l for l in grp]
                c_d = []
                for a in rows:
                    p6 = int(prev[a, lane]) & 63
                    c_d.append(costs[a, lane, np.arange(64) ^ p6])
                d0, d1, d2, d3, opt_cost = min_plus_xor_4(c_d[0], c_d[1], c_d[2], c_d[3])
                total_est += opt_cost
                for a, d_val in zip(rows, (d0, d1, d2, d3)):
                    v_new = (int(prev[a, lane]) & 63) ^ d_val
                    w7 = v_new | (((v_new >> 5) ^ int(g_post[a, lane])) << 6)
                    if int(q_new[a, cols[lane]]) != w7:
                        words_changed += 1
                    q_new[a, cols[lane]] = np.uint8(w7)

    st_new = mixed_rank_and_anf(q_new, batch_k)
    assert st_new["anf_9_11_13_nz"] == 0, f"ANF nonzeros remain: {st_new}"
    m_frozen = eval_angle_words(q_new, edges, w, o)
    m_ref, q_ref, w_ref, o_ref = refit_and_eval(q_new, edges, w, o, free_1b_cols)
    print(
        f"    {label} B{batch_k} ANF{{9,11,13}}=0: changed={words_changed} words (est={total_est:.2f} mHa^2) | "
        f"frozen e1/e2={m_frozen['e1_mHa']:.4f}/{m_frozen['e2_mHa']:.4f} | "
        f"refit e1/e2={m_ref['e1_mHa']:.4f}/{m_ref['e2_mHa']:.4f} (lam={m_ref['lambda_eff']:.5f}) green={m_ref['all_green']}",
        flush=True,
    )
    return {
        "label": label,
        "batch_k": batch_k,
        "words_changed": words_changed,
        "est_cost_mHa2": total_est,
        "ranks_before": st0,
        "ranks_after": st_new,
        "before": m0,
        "frozen": m_frozen,
        "refit": m_ref,
        "state": (q_ref, w_ref, o_ref),
    }


# ============================================================================
# ATTACK 2C: High-Bank Elimination Audit (M16 banks on B14)
# ============================================================================

def attack_2c_bank_elim_audit(
    q_init: np.ndarray,
    edges: np.ndarray,
    w_init: np.ndarray,
    o_init: np.ndarray,
    batch_k: int = 14,
) -> dict:
    """Measure exact minimum cost of merging 1..3 M16 high banks on B14 (Δ[h,:] = Δ[h',:] ^ const)."""
    print(f"\n  --- Attack 2C: High-Bank Elimination Audit (M16, B{batch_k}) ---", flush=True)
    A = len(q_init)
    cols = [5 * batch_k + j for j in range(5)]
    prev = q_init[:, 5 * (batch_k - 1) : 5 * batch_k]
    post = q_init[:, cols]
    delta6 = ((prev ^ post) & 63).astype(np.uint8)
    costs = compute_exact_word_costs_batch(q_init, edges, w_init, o_init, batch_k, gamma_1b=2.0)

    H16_full = A // 16
    # Precompute bank delta cost: cost_d[h, l, lane, d] = costs[16*h+l, lane, (prev&63)^d]
    cost_d = np.empty((H16_full, 16, 5, 64), dtype=np.float64)
    for h in range(H16_full):
        for l in range(16):
            a = 16 * h + l
            for lane in range(5):
                p6 = int(prev[a, lane]) & 63
                cost_d[h, l, lane] = costs[a, lane, np.arange(64) ^ p6]

    # For every ordered pair (h_victim, h_donor), best cost to set Δ[h_victim, l, lane] = Δ[h_donor, l, lane] ^ c[lane]
    # Note: skip banks 0..4 (1-body rows) as victims unless super cheap
    best_merges = []
    for hv in range(5, H16_full):
        best_pair = (math.inf, -1)
        for hd in range(H16_full):
            if hd == hv:
                continue
            tot = 0.0
            d_donor = delta6[16 * hd : 16 * hd + 16]  # (16, 5)
            for lane in range(5):
                # Try all 64 XOR offsets c for this lane!
                # cands: (16, 64) = d_donor[:, lane][:, None] ^ np.arange(64)[None, :]
                cands = d_donor[:, lane][:, None] ^ np.arange(64)[None, :]
                c_vals = cost_d[hv, np.arange(16)[:, None], lane, cands]  # (16, 64)
                tot += float(np.min(np.sum(c_vals, axis=0)))
            if tot < best_pair[0]:
                best_pair = (tot, hd)
        best_merges.append((best_pair[0], hv, best_pair[1]))
    best_merges.sort(key=lambda z: z[0])
    top5 = [{"victim_bank": hv, "donor_bank": hd, "est_mHa2": round(c, 3)} for c, hv, hd in best_merges[:5]]
    print(f"    Cheapest single M16 bank merges on B{batch_k}: {top5}", flush=True)
    return {"top5_single_bank_merges": top5}


def compile_and_verify_batch(prev: np.ndarray, post: np.ndarray, label: str, try_112: bool = True) -> dict:
    """Compile batch via isolated low-RSS subprocesses (#103 dynamic38 + #112 4|7 hybrid + 64-shot Kickmix)."""
    out = {}
    tmp_npz = WS_ROOT / f"_tmp_batch_{label}.npz"
    np.savez(tmp_npz, prev=prev.astype(np.uint8), post=post.astype(np.uint8))

    # 1. #103 dynamic38 strict-XOR in isolated subprocess (<= 110 MB RSS!)
    tmp_j38 = WS_ROOT / f"_tmp_d38_{label}.json"
    p38 = subprocess.run(
        [sys.executable, "-B", str(WS_ROOT / "compile_verify_batch.py"), "dynamic38", str(tmp_npz), str(tmp_j38), "0", "64"],
        capture_output=True,
        text=True,
        timeout=180,
    )
    if p38.returncode == 0 and tmp_j38.exists():
        out["dynamic38_strict"] = json.loads(tmp_j38.read_text())
    else:
        out["dynamic38_strict"] = {"error": f"rc={p38.returncode}", "stderr": p38.stderr[-400:]}
    tmp_j38.unlink(missing_ok=True)

    # 2. #112 hybrid compiler in isolated subprocess (handles 4|7 + ANF {9,11,13} omission!)
    if try_112:
        tmp_j112 = WS_ROOT / f"_tmp_112_{label}.json"
        p112 = subprocess.run(
            [sys.executable, "-B", str(WS_ROOT / "compile_112_batch.py"), str(tmp_npz), str(tmp_j112), "64"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if p112.returncode == 0 and tmp_j112.exists():
            out["hybrid112_47"] = json.loads(tmp_j112.read_text())
        else:
            out["hybrid112_47"] = {"error": f"rc={p112.returncode}", "stderr": p112.stderr[-400:]}
        tmp_j112.unlink(missing_ok=True)

    tmp_npz.unlink(missing_ok=True)
    print(f"    [REAL COMPILER + 64-SHOT KICKMIX] {label}: {out}", flush=True)
    return out


def main():
    t0 = time.perf_counter()
    print("=== NEAR-MISS 2 (DOOR A) LIVE REPAIR: ITERATIVE SCHUR BIT-FLIP GF(2) REDUCTION ===", flush=True)

    t_margin = load_table(SRC_106 / "exports/15_95_29_margin.npz", is_continuous_105=False)
    q0 = t_margin["angle_words"]
    edges = t_margin["tree_edges"]
    w0 = t_margin["W"]
    o0 = t_margin["native_o"]

    # Baseline real compiler cost of untouched B14 on 15_95_29_margin
    print("\n  --- Baseline B14 Real Compiler Cost (15_95_29_margin) ---", flush=True)
    base_ccx = compile_and_verify_batch(q0[:, 65:70], q0[:, 70:75], "margin_B14_baseline", try_112=True)

    # Attack 2A: Iterative exact-Schur GF(2) mixed-rank reduction for BOTH M=8 (3|8) and M=16 (4|7)
    res_2a_m8 = attack_2a_rank_reduction(q0, edges, w0, o0, M_split=8, batch_k=14, max_drops=12, e2_stop=19.95)
    res_2a_m16 = attack_2a_rank_reduction(q0, edges, w0, o0, M_split=16, batch_k=14, max_drops=12, e2_stop=19.95)

    # Compile & verify the best ALL-GREEN states from Attack 2A!
    comp_2a_m8 = None
    if res_2a_m8["best_all_green_drop"] > 0:
        qb, wb, ob = res_2a_m8["best_state"]
        comp_2a_m8 = compile_and_verify_batch(qb[:, 65:70], qb[:, 70:75], f"margin_B14_2A_M8_drop{res_2a_m8['best_all_green_drop']}", try_112=True)
        out_p = WS_ROOT / f"nm2_margin_B14_M8_r{res_2a_m8['best_all_green_ranks']['rank_M8']}.npz"
        h_npz = save_physical_npz(out_p, qb, edges, wb, ob)
        comp_2a_m8["saved_npz"] = str(out_p.resolve())
        comp_2a_m8["npz_sha256"] = h_npz
    res_2a_m8.pop("best_state", None)

    comp_2a_m16 = None
    if res_2a_m16["best_all_green_drop"] > 0:
        qb, wb, ob = res_2a_m16["best_state"]
        comp_2a_m16 = compile_and_verify_batch(qb[:, 65:70], qb[:, 70:75], f"margin_B14_2A_M16_drop{res_2a_m16['best_all_green_drop']}", try_112=True)
        out_p = WS_ROOT / f"nm2_margin_B14_M16_r{res_2a_m16['best_all_green_ranks']['rank_M16']}.npz"
        h_npz = save_physical_npz(out_p, qb, edges, wb, ob)
        comp_2a_m16["saved_npz"] = str(out_p.resolve())
        comp_2a_m16["npz_sha256"] = h_npz
    res_2a_m16.pop("best_state", None)

    # Attack 2B: Exact min-plus XOR ANF {9, 11, 13} kill on B14 of 15_95_29_margin AND 15_95_29_compressed!
    res_2b_margin = attack_2b_kill_anf_9_11_13("margin", q0, edges, w0, o0, batch_k=14)
    comp_2b_margin = None
    qb, wb, ob = res_2b_margin.pop("state")
    comp_2b_margin = compile_and_verify_batch(qb[:, 65:70], qb[:, 70:75], "margin_B14_2B_anf91113", try_112=True)
    if res_2b_margin["refit"]["all_green"]:
        out_p = WS_ROOT / "nm2_margin_B14_anf91113_green.npz"
        h_npz = save_physical_npz(out_p, qb, edges, wb, ob)
        comp_2b_margin["saved_npz"] = str(out_p.resolve())
        comp_2b_margin["npz_sha256"] = h_npz

    # Also test Attack 2B on 15_95_29_compressed B14 (already m=20 -> 254 CCX; killing {9,11,13} drops to 211 CCX if green!)
    t_comp = load_table(SRC_106 / "exports/15_95_29_compressed.npz", is_continuous_105=False)
    res_2b_comp = attack_2b_kill_anf_9_11_13("compressed_B14", t_comp["angle_words"], t_comp["tree_edges"], t_comp["W"], t_comp["native_o"], batch_k=14)
    qc, wc, oc = res_2b_comp.pop("state")
    comp_2b_comp = None
    if res_2b_comp["refit"]["all_green"]:
        comp_2b_comp = compile_and_verify_batch(qc[:, 65:70], qc[:, 70:75], "compressed_B14_2B_anf91113", try_112=True)
        out_p = WS_ROOT / "nm2_compressed_B14_anf91113_green.npz"
        h_npz = save_physical_npz(out_p, qc, t_comp["tree_edges"], wc, oc)
        comp_2b_comp["saved_npz"] = str(out_p.resolve())
        comp_2b_comp["npz_sha256"] = h_npz

    # Attack 2C: High-bank elimination audit
    res_2c = attack_2c_bank_elim_audit(q0, edges, w0, o0, batch_k=14)

    payload = {
        "seconds": round(time.perf_counter() - t0, 2),
        "peak_rss_bytes": peak_rss_bytes(),
        "baseline_B14_ccx": base_ccx,
        "attack_2a_M8": {**res_2a_m8, "compiled_best": comp_2a_m8},
        "attack_2a_M16": {**res_2a_m16, "compiled_best": comp_2a_m16},
        "attack_2b_margin_anf": {**res_2b_margin, "compiled": comp_2b_margin},
        "attack_2b_compressed_anf": {**res_2b_comp, "compiled": comp_2b_comp},
        "attack_2c_bank_elim": res_2c,
    }
    (WS_ROOT / "results_nm2.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved results_nm2.json in {payload['seconds']}s, peak RSS = {peak_rss_bytes()/(1024**2):.1f} MB")


if __name__ == "__main__":
    main()
