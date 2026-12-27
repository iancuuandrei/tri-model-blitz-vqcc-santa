#!/usr/bin/env python3
"""
lp_solver.py — Clean cutting-plane HiGHS minimax LP solver with ANGLE_PROOF.md free global offset
(realized at ZERO Toffoli / ZERO extra rotation cost via complementary X-wrapped rotations!).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

MASK64 = (1 << 64) - 1


def solve_lp_w26(Y, k_arr, target_u64, tol_u64, n_tun_wraps: int = 7, free_offset: bool = True):
    """Exact cutting-plane HiGHS minimax LP for 26-slot cyclic ring + n_tun_wraps wraps."""
    N = len(Y)
    phase = np.zeros(N, dtype=np.uint64)
    fire_slots = np.empty((26, N), dtype=np.uint8)
    for p in range(26):
        j = (p - k_arr) % 26
        bit = ((Y >> j) & 1).astype(np.uint8)
        fire_slots[p] = bit
        phase += bit.astype(np.uint64) * np.uint64(1 << (p + 28))

    fire_wraps = np.empty((10, N), dtype=np.uint8)
    for p in range(10):
        cond = (k_arr > p).astype(np.uint8)
        bit = (fire_slots[p] & cond).astype(np.uint8)
        fire_wraps[p] = bit
        ang = (((1 << (p + 54)) - (1 << (p + 28))) & MASK64) if p < n_tun_wraps else ((1 << (p + 54)) & MASK64)
        phase += bit.astype(np.uint64) * np.uint64(ang)

    diff = (phase - target_u64).view(np.int64).astype(np.float64)
    tol_f = tol_u64.astype(np.float64)
    raw_worst_ratio = float(np.max(np.abs(diff) / tol_f))

    cols = [fire_slots, fire_wraps[:n_tun_wraps]]
    if free_offset:
        cols.append(np.ones((1, N), dtype=np.uint8))
    F = np.vstack(cols)
    M = F.shape[0]
    SCALE = 1e-11
    diff_s = diff * SCALE
    tol_s = tol_f * SCALE

    margin_vec = tol_s - np.abs(diff_s)
    idx_bad = np.argpartition(margin_vec, 300)[:300]
    idx_rat = np.argpartition(-np.abs(diff_s) / tol_s, 150)[:150]
    active = set(idx_bad.tolist()) | set(idx_rat.tolist()) | set(range(64))

    best_m = -1e30
    best_d = np.zeros(M, dtype=np.int64)
    for _ in range(18):
        act_arr = np.array(sorted(active), dtype=np.int64)
        Fa = F[:, act_arr].T.astype(np.float64)
        da = diff_s[act_arr]
        ta = tol_s[act_arr]
        K = len(act_arr)
        c_obj = np.zeros(M + 1, dtype=np.float64)
        c_obj[M] = -1.0
        A_ub = np.empty((2 * K, M + 1), dtype=np.float64)
        A_ub[:K, :M] = Fa
        A_ub[:K, M] = 1.0
        A_ub[K:, :M] = -Fa
        A_ub[K:, M] = 1.0
        b_ub = np.empty(2 * K, dtype=np.float64)
        b_ub[:K] = ta - da
        b_ub[K:] = ta + da
        bounds = [(-1e5, 1e5)] * M + [(-1e6, 1e6)]
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        if not res.success:
            break
        d_int = np.round(res.x[:M] / SCALE).astype(np.int64)
        delta_all = F.T.astype(np.float64) @ d_int.astype(np.float64)
        new_err = diff + delta_all
        margins = tol_f - np.abs(new_err)
        min_m = float(np.min(margins))
        if min_m > best_m:
            best_m = min_m
            best_d = d_int.copy()
        if min_m >= res.x[M] / SCALE - 1e4:
            break
        worst_idx = np.argpartition(margins, 120)[:120]
        new_added = 0
        for wi in worst_idx.tolist():
            if wi not in active:
                active.add(wi)
                new_added += 1
        if new_added == 0:
            break

    # Compute exact integer uint64 phase error to avoid float64 rounding drift!
    slot_ang = [((1 << (p + 28)) + int(best_d[p])) & MASK64 for p in range(26)]
    wrap_ang = [(((1 << (p + 54)) - (1 << (p + 28))) + int(best_d[26 + p])) & MASK64 for p in range(n_tun_wraps)]
    offset_u64 = (int(best_d[26 + n_tun_wraps]) & MASK64) if free_offset else 0

    tot_phase = np.full(N, np.uint64(offset_u64), dtype=np.uint64)
    for p in range(26):
        tot_phase += fire_slots[p].astype(np.uint64) * np.uint64(slot_ang[p])
    for p in range(10):
        ang = wrap_ang[p] if p < n_tun_wraps else ((1 << (p + 54)) & MASK64)
        tot_phase += fire_wraps[p].astype(np.uint64) * np.uint64(ang)

    err_i64 = (tot_phase - target_u64).view(np.int64)
    abs_err = np.abs(err_i64).astype(np.float64)
    margins_ex = tol_f - abs_err
    exact_m = float(np.min(margins_ex))
    worst_rat_idx = int(np.argmax(abs_err / tol_f))
    worst_rat = float(abs_err[worst_rat_idx] / tol_f[worst_rat_idx])

    if exact_m > 0:
        n_rot = 26 + n_tun_wraps
        n_fix_t = 4 if n_tun_wraps <= 7 else 0  # 1 T (wrap 7) + 3 T (wrap 8 controlled-S)
        t_per_rot = 0.56 * np.log2(n_rot * float(1 << 64) / (np.pi * exact_m)) + 5.3
        c_rot = (n_rot * t_per_rot + n_fix_t) / 4.0
    else:
        c_rot = float("inf")

    return dict(
        raw_worst_ratio=raw_worst_ratio,
        final_margin=exact_m,
        worst_ratio=worst_rat,
        worst_rat_x=worst_rat_idx + 1,
        c_rot=c_rot,
        slot_ang=slot_ang,
        wrap_ang=wrap_ang,
        offset_u64=offset_u64,
        d=best_d,
    )
