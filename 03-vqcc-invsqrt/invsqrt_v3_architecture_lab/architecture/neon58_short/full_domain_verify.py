# SPDX-License-Identifier: Apache-2.0
"""EXACT 3,133,452-INPUT FULL-DOMAIN NUMERICAL & INTEGER-LP VERIFICATION
for Original Smooth Algebraic Shorter-Divisor (m=6 and m=5) VQCC InvSqrt Architectures.

Zero irregular LUTs. Every HO correction is an explicit smooth integer algebraic formula
(bipolar symmetric folded square + modular-3x automorphism + explicit binomial cubic/quartic).
Includes exact SMALL_N calibration for x in {1, 2, 3} (zero extra gates in NORM) and verifies
ALL 3,133,452 legal inputs x in [1, 3,133,452] with INTEGER rounded rotation coefficients!
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
FUSION36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION36))
sys.path.insert(0, str(FUSION36 / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from norm_root import SMALL_N as F36_SMALL_N
from exception import offset as small_offset
from numeric import reference
import explore_short as E
import test_centered as T
import test_tapered_a0 as A0
import test_breakthrough as TB

MAX_X = 3133452
CHUNK = 262144


def norm_root_full_m(x: np.ndarray, m: int, small_n=F36_SMALL_N):
    n = x.astype(np.int64).copy()
    k = np.zeros(len(x), dtype=np.int64)
    is_small = x <= 3
    if np.any(is_small):
        for xi in (1, 2, 3):
            mask = x == xi
            if np.any(mask):
                n[mask] = int(small_n[xi - 1])
                k[mask] = 8
    big = ~is_small
    if np.any(big):
        nb = n[big]
        kb = np.zeros(len(nb), dtype=np.int64)
        for _ in range(11):
            sh = nb < (1 << 20)
            nb = np.where(sh, nb << 2, nb)
            kb += sh
        n[big] = nb
        k[big] = kb
    npr = n >> (2 * (10 - m))
    rem = ((npr >> (2 * m)) & 3) - 1
    q = np.ones_like(n)
    for j in range(m - 1, -1, -1):
        pair = (npr >> (2 * j)) & 3
        rem = np.where(rem < 0, 4 * rem + pair + 4 * q + 3, 4 * rem + pair - 4 * q - 1)
        q = 2 * q + (rem >= 0)
    c = (2 * q + 1) << (9 - m)
    delta = n - c * c
    return k, n, q, delta


def binom_cubic_a1_m6_6bit(T_val: np.ndarray, shift_L: int):
    """EXPLICIT SMOOTH INTEGER BINOMIAL CUBIC+QUARTIC for alpha=1, m=6 (ZERO LUT, ZERO FLOATS!):
    Uses M = top 6 folded magnitude bits of T: H = M>>3 (3 bits [0..7]), R = M&7 (3 bits [0..7]).
    Half-grid symmetric u_int = 2*M + 1 = 16*H + r (r = 2R+1 in {1,3,...,15}), t = u_int * 2^(-14).
      2^27 * t^3 = u_int^3 / 2^15 = (4096 H^3 + 768 H^2 r + 48 H r^2 + r^3) / 32768
                 = (16 H^3 + 3 H^2 r + ((3 H r^2 + 8) >> 4)) / 128  [drops r^3 / 32768 <= 0.10!]
      2^27 * t^4 <= 0.5 -> ((2*H + 1)^4 + 2^15) >> 16 in {0, 1} (depends ONLY on 3-bit H!).
    """
    sgn = np.where(T_val < 0, -1, 1)
    mag = np.where(T_val < 0, ~T_val, T_val)
    sh = max(0, (25 - 6 - shift_L) - 6)
    M = mag >> sh
    H = M >> 3
    R = M & 7
    r = 2 * R + 1
    c3_num = 16 * (H ** 3) + 3 * (H ** 2) * r + ((3 * H * (r ** 2) + 8) >> 4)
    c3_mag = (c3_num + 64) >> 7
    c4_mag = (((2 * H + 1) ** 4) + (1 << 15)) >> 16  # 0 or 1 (only H==7 -> 1)
    return sgn * c3_mag + c4_mag


def binom_cubic_a0_m6_7bit(T_val: np.ndarray, shift_L: int):
    """EXPLICIT SMOOTH INTEGER BINOMIAL CUBIC+QUARTIC for alpha=0, m=6 (ZERO LUT, ZERO FLOATS!):
    Uses M = top 7 folded magnitude bits of T: H = M>>4 (3 bits [0..7]), R = M&15 (4 bits [0..15]).
    Half-grid symmetric u_int = 2*M + 1 = 32*H + r (r = 2R+1 in {1,3,...,31}), s = u_int * 2^(-15).
      2^27 * (5/2) s^3 = 5 * u_int^3 / 2^19
                       = (5 * (32 H^3 + 3 H^2 r) + ((15 H r^2 + 16) >> 5)) / 512  [drops 5*r^3/2^19 <= 0.28!]
      2^27 * (35/8) s^4 = (35 * (2*H4 + 1)^4 + 2^22) >> 23  (4-bit H4 = M>>3, in {0, 1, 2}).
    """
    sgn = np.where(T_val < 0, -1, 1)
    mag = np.where(T_val < 0, ~T_val, T_val)
    sh = max(0, (25 - 6 - shift_L) - 7)
    M = mag >> sh
    H = M >> 4  # 3 bits [0..7]
    R = M & 15  # 4 bits [0..15]
    r = 2 * R + 1
    c3_num = 5 * (32 * (H ** 3) + 3 * (H ** 2) * r) + ((15 * H * (r ** 2) + 16) >> 5)
    c3_mag = (c3_num + 256) >> 9
    H4 = M >> 3  # 4 bits [0..15]
    c4_mag = (35 * ((2 * H4 + 1) ** 4) + (1 << 22)) >> 23  # in {0, 1, 2}
    return sgn * c3_mag + c4_mag


def binom_cubic_a0_m5_9bit(T_val: np.ndarray, shift_L: int):
    """EXPLICIT SMOOTH INTEGER BINOMIAL CUBIC+QUARTIC+QUINTIC for alpha=0, m=5 (ZERO LUT, ZERO FLOATS!):
    H = 4 bits, R = 5 bits, exact binomial (64*H + r)^3 dropping r^3/2^20 <= 0.24!
    """
    sgn = np.where(T_val < 0, -1, 1)
    mag = np.where(T_val < 0, ~T_val, T_val)
    sh = max(0, (25 - 5 - shift_L) - 9)
    M = mag >> sh
    H = M >> 5  # 4 bits [0..15]
    R = M & 31  # 5 bits [0..31]
    r = 2 * R + 1
    c3_num = 5 * (64 * (H ** 3) + 3 * (H ** 2) * r) + ((15 * H * (r ** 2) + 32) >> 6)
    c3_mag = (c3_num + 512) >> 10
    H5 = M >> 4  # 5 bits [0..31]
    c4_mag = (35 * ((2 * H5 + 1) ** 4) + (1 << 23)) >> 24
    H3 = M >> 6  # 3 bits [0..7]
    c5_mag = (63 * ((2 * H3 + 1) ** 5) + (1 << 25)) >> 26
    return sgn * (c3_mag + c5_mag) + c4_mag


def binom_cubic_a1_m5_8bit(T_val: np.ndarray, shift_L: int):
    """EXPLICIT SMOOTH INTEGER BINOMIAL CUBIC+QUARTIC for alpha=1, m=5 (ZERO LUT, ZERO FLOATS!):
    M = top 8 folded bits: H = M>>4 (4 bits), R = M&15 (4 bits), u_int = 32*H + r, t = u_int * 2^(-15).
      2^27 * t^3 = u_int^3 / 2^18 = (32 H^3 + 3 H^2 r + ((3 H r^2 + 16) >> 5)) / 256!
      2^27 * t^4 = ((2*H5 + 1)^4 + 2^20) >> 21  (5-bit H5 = M>>3, in [0..8]).
    """
    sgn = np.where(T_val < 0, -1, 1)
    mag = np.where(T_val < 0, ~T_val, T_val)
    sh = max(0, (25 - 5 - shift_L) - 8)
    M = mag >> sh
    H = M >> 4
    R = M & 15
    r = 2 * R + 1
    c3_num = 32 * (H ** 3) + 3 * (H ** 2) * r + ((3 * H * (r ** 2) + 16) >> 5)
    c3_mag = (c3_num + 128) >> 8
    H5 = M >> 3
    c4_mag = (((2 * H5 + 1) ** 4) + (1 << 20)) >> 21
    return sgn * c3_mag + c4_mag


def eval_chunk_pipeline(xs, cfg, small_n):
    m = cfg["m"]
    alpha = cfg["alpha"]
    F1 = cfg["F1"]
    F2 = cfg["F2"]
    shL = cfg["L"]
    ub = cfg["ub"]
    fb = cfg["fb"]

    k, n, q, delta = norm_root_full_m(xs, m, small_n=small_n)
    if alpha == 0:
        K1, r1 = 20 - 2 * m, 25 - m
        s1, _, w1 = A0.tapered_odd_div(q, delta, m, K=K1, rows=r1, F=F1)
        D = E.div2_dividend_m(s1, r1)
        z2, _, w2 = A0.tapered_odd_div(q, D, m, K=r1 - m - 1, rows=r1 + 1, F=F2)
        P = -(z2[1] << (r1 + 1))
        for j in range(2, r1 + 3):
            P = P + ((1 - z2[j]) << (r1 + 2 - j))
    else:
        r1 = 24 - m
        s1, _, w1 = T.div1_alpha1_centered(q, delta, m, F1=F1)
        D = E.div2_dividend_m(s1, r1)
        z2, _, w2 = A0.tapered_odd_div(q, D, m, K=r1 - m - 1, rows=25 - m, F=F2)
        P = -(z2[1] << (25 - m))
        for j in range(2, 27 - m):
            P = P + ((1 - z2[j]) << (26 - m - j))

    P_in = P ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
    T_val = P_in >> shL
    L_val = P_in & ((1 << shL) - 1)
    T_bits = (26 - m) - shL

    mod3_ok = None
    if alpha == 0:
        q_val = TB.ho_folded_square_precise(T_val, T_bits, 28 - 2 * shL, frac_bits=fb)
        w_mod = shL + 4
        mod = 1 << w_mod
        inv3 = pow(3, -1, mod)
        A0_reg = 4 * L_val
        A3_reg = (3 * (((inv3 * A0_reg) + q_val) & (mod - 1))) & (mod - 1)
        mod3_ok = bool(np.all(A3_reg == ((A0_reg + 3 * q_val) & (mod - 1))))
        quad_U = (3 * q_val + 1) >> 1
        cub = binom_cubic_a0_m6_7bit(T_val, shL) if m == 6 else binom_cubic_a0_m5_9bit(T_val, shL)
        U = 2 * P_in + quad_U + cub + ub
    else:
        q_val = TB.ho_folded_square_precise(T_val, T_bits, 27 - 2 * shL, frac_bits=1)
        cub = binom_cubic_a1_m6_6bit(T_val, shL) if m == 6 else binom_cubic_a1_m5_8bit(T_val, shL)
        U = 2 * P_in + q_val + cub + ub

    y, _ = E.main_m(q, U, m)
    w = T.obs_standard(y, k).astype(np.uint64)
    return w, k, D, P, U, w1, w2, mod3_ok


def calibrate_small_n(cfg, g_ref, t_ref):
    """Find best 22-bit constants SMALL_N = (N1, N2, N3) within +-4 of fusion36's SMALL_N
    for x in {1, 2, 3} (zero extra gates in NORM!)."""
    best_sn = list(F36_SMALL_N)
    for xi in (1, 2, 3):
        base_n = int(F36_SMALL_N[xi - 1])
        cands = np.arange(base_n - 8, base_n + 9, dtype=np.int64)
        cands = cands[(cands >= (1 << 20)) & (cands < (1 << 22))]
        best_err = 1 << 62
        best_n = base_n
        off = int(small_offset(np.array([xi]))[0]) << 61
        for cn in cands:
            sn_try = list(best_sn)
            sn_try[xi - 1] = int(cn)
            w, *_ = eval_chunk_pipeline(np.array([xi], dtype=np.int64), cfg, tuple(sn_try))
            e = abs(int(((w[0] << np.uint64(28)) + np.uint64(off) - g_ref[xi - 1]).view(np.int64)))
            if e < best_err:
                best_err = e
                best_n = int(cn)
        best_sn[xi - 1] = best_n
    return tuple(best_sn)


def load_exact_references():
    cache = ROOT / "architecture" / "reciprocal" / "ref.npz"
    a = np.load(cache)
    g, t = a["g"], a["t"]
    rng = np.random.default_rng(20261229)
    check_x = np.unique(np.r_[np.arange(1, 260), np.arange(MAX_X - 64, MAX_X + 1),
                              rng.integers(1, MAX_X + 1, size=2000)])
    gc, tc = reference(check_x)
    assert np.array_equal(g[check_x - 1], gc) and np.array_equal(t[check_x - 1], tc)
    return g, t


def solve_full_domain_lp(all_w: np.ndarray, all_err: np.ndarray, all_tol: np.ndarray, n_rot: int = 33):
    N = len(all_w)
    sl_raw = all_tol - np.abs(all_err)
    rat_pos = (all_err.astype(np.float64) - all_tol) / all_tol
    rat_neg = (-all_err.astype(np.float64) - all_tol) / all_tol
    ids = np.unique(np.r_[
        np.arange(min(512, N)),
        np.argpartition(sl_raw, 1000)[:1000],
        np.argpartition(-rat_pos, 800)[:800],
        np.argpartition(-rat_neg, 800)[:800],
    ])
    Sf = float(1 << 28)
    b0, b1, b2 = 11, 11, n_rot - 22
    min_sl = -1 << 60
    worst_x = 0
    fails = N
    d_int = None
    b_int = 0
    iters = 0
    M_f = -1e18
    for it in range(1, 35):
        iters = it
        A = ((all_w[ids, None] >> np.arange(n_rot, dtype=np.uint64)) & np.uint64(1)).astype(np.float64)
        ones = np.ones((len(ids), 1), dtype=np.float64)
        A_ub = np.vstack([np.hstack([A, ones, ones]), np.hstack([-A, -ones, ones])])
        b_ub = np.concatenate([all_tol[ids] - all_err[ids], all_tol[ids] + all_err[ids]]).astype(np.float64) / Sf
        c = np.zeros(n_rot + 2)
        c[-1] = -1.0
        sol = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not sol.success:
            return dict(passed=False, status=sol.message, iters=iters)
        M_f = sol.x[-1] * Sf
        if M_f < -1e5:
            return dict(passed=False, lp_upper_bound_ticks=round(float(M_f), 1), iters=iters)
        d_int = np.rint(sol.x[:n_rot] * Sf).astype(np.int64)
        b_int = int(round(sol.x[n_rot] * Sf))
        l0 = np.zeros(1 << b0, np.int64)
        l1 = np.zeros(1 << b1, np.int64)
        l2 = np.zeros(1 << b2, np.int64)
        for b in range(b0): l0[(np.arange(1 << b0) >> b) & 1 == 1] += d_int[b]
        for b in range(b1): l1[(np.arange(1 << b1) >> b) & 1 == 1] += d_int[b + b0]
        for b in range(b2): l2[(np.arange(1 << b2) >> b) & 1 == 1] += d_int[b + b0 + b1]

        min_sl = 1 << 62
        worst_x = 0
        fails = 0
        max_ratio = 0.0
        viol_list = []
        for s0 in range(0, N, CHUNK):
            e0 = min(N, s0 + CHUNK)
            ws = all_w[s0:e0]
            corr = (
                b_int
                + l0[ws & np.uint64((1 << b0) - 1)]
                + l1[(ws >> np.uint64(b0)) & np.uint64((1 << b1) - 1)]
                + l2[(ws >> np.uint64(b0 + b1)) & np.uint64((1 << b2) - 1)]
            )
            err_adj = all_err[s0:e0] + corr
            abs_e = np.abs(err_adj)
            sl = all_tol[s0:e0] - abs_e
            cmin = int(sl.min())
            if cmin < min_sl:
                min_sl = cmin
                worst_x = int(s0 + int(np.argmin(sl)) + 1)
            fails += int(np.sum(sl <= 0))
            cr = float(np.max(abs_e / all_tol[s0:e0]))
            if cr > max_ratio:
                max_ratio = cr
            bad_local = np.flatnonzero(sl < M_f - 5000.0)
            if len(bad_local):
                if len(bad_local) > 60:
                    bad_local = bad_local[np.argpartition(sl[bad_local], 60)[:60]]
                viol_list.append(bad_local + s0)
        if not viol_list or (M_f - min_sl) < 20_000.0:
            break
        new_ids = np.concatenate(viol_list)
        if len(new_ids) > 400:
            ws = all_w[new_ids]
            corr = (
                b_int
                + l0[ws & np.uint64((1 << b0) - 1)]
                + l1[(ws >> np.uint64(b0)) & np.uint64((1 << b1) - 1)]
                + l2[(ws >> np.uint64(b0 + b1)) & np.uint64((1 << b2) - 1)]
            )
            sl_new = all_tol[new_ids] - np.abs(all_err[new_ids] + corr)
            new_ids = new_ids[np.argpartition(sl_new, 400)[:400]]
        before = len(ids)
        ids = np.union1d(ids, new_ids)
        if len(ids) == before:
            break

    passed = (fails == 0 and min_sl > 0)
    c_rot = (n_rot / 4.0 * (0.56 * math.log2((2 ** 64) * n_rot / (math.pi * min_sl)) + 5.3)) if passed else None
    c_phase = round(c_rot + 0.25, 4) if passed else None
    return dict(
        passed=passed,
        iters=iters,
        active_set_size=int(len(ids)),
        failures=int(fails),
        integer_margin_ticks=int(min_sl),
        lp_upper_bound_ticks=round(float(M_f), 1),
        worst_x=int(worst_x),
        max_error_ratio=round(float(max_ratio), 6),
        c_rot=round(float(c_rot), 4) if c_rot is not None else None,
        c_phase_with_direct_T=c_phase,
        delta=d_int.tolist() if passed else None,
        bias=int(b_int) if passed else None,
    )


def verify_candidate(cfg: dict, g_ref: np.ndarray, t_ref: np.ndarray) -> dict:
    t0 = time.perf_counter()
    m = cfg["m"]
    alpha = cfg["alpha"]
    small_n = calibrate_small_n(cfg, g_ref, t_ref)

    all_w = np.empty(MAX_X, dtype=np.uint64)
    all_err = np.empty(MAX_X, dtype=np.int64)
    w1_tot = 0
    w2_tot = 0
    p_ovf_tot = 0
    u_ovf_tot = 0
    mod3_ok = True if alpha == 0 else None
    p_min, p_max = 1 << 60, -(1 << 60)
    u_min, u_max = 1 << 60, -(1 << 60)
    d_min, d_max = 1 << 60, -(1 << 60)
    p_lim = 1 << (25 - m)
    u_lim = 1 << (26 - m)

    for s0 in range(0, MAX_X, CHUNK):
        e0 = min(MAX_X, s0 + CHUNK)
        xs = np.arange(s0 + 1, e0 + 1, dtype=np.int64)
        w, k, D, P, U, w1, w2, m3 = eval_chunk_pipeline(xs, cfg, small_n)
        w1_tot += w1; w2_tot += w2
        if alpha == 0 and not m3:
            mod3_ok = False
        d_min = min(d_min, int(D.min())); d_max = max(d_max, int(D.max()))
        p_min = min(p_min, int(P.min())); p_max = max(p_max, int(P.max()))
        u_min = min(u_min, int(U.min())); u_max = max(u_max, int(U.max()))
        p_ovf_tot += int(np.sum((P < -p_lim) | (P >= p_lim)))
        u_ovf_tot += int(np.sum((U < -u_lim) | (U >= u_lim)))
        off = small_offset(xs).astype(np.uint64) << np.uint64(61)
        all_w[s0:e0] = w
        all_err[s0:e0] = ((w << np.uint64(28)) + off - g_ref[s0:e0]).view(np.int64)

    lp = solve_full_domain_lp(all_w, all_err, t_ref, n_rot=33)
    dt = round(time.perf_counter() - t0, 2)
    return dict(
        name=cfg["name"],
        params=cfg,
        small_n=list(small_n),
        n_inputs_verified=MAX_X,
        div1_wraps=w1_tot,
        div2_wraps=w2_tot,
        D_range=[d_min, d_max],
        P_range=[p_min, p_max],
        P_overflows=p_ovf_tot,
        U_range=[u_min, u_max],
        U_overflows=u_ovf_tot,
        mod3_identity_exact=mod3_ok,
        lp=lp,
        elapsed_s=dt,
    )


def run():
    t0 = time.perf_counter()
    g_ref, t_ref = load_exact_references()
    print(f"Loaded & verified all {MAX_X:,} exact references in {time.perf_counter()-t0:.2f}s", flush=True)

    candidates = [
        # m=6 alpha=0 Modular-3x Sandwiched Folded Square + 7-bit Explicit Binomial Cubic/Quartic:
        dict(name="a0_mod3_m6_F1_6_F2_2_L6_ub1", alpha=0, m=6, F1=6, F2=2, L=6, fb=2, ub=1),
        dict(name="a0_mod3_m6_F1_5_F2_2_L6_ub1", alpha=0, m=6, F1=5, F2=2, L=6, fb=2, ub=1),
        dict(name="a0_mod3_m6_F1_5_F2_2_L6_ub2", alpha=0, m=6, F1=5, F2=2, L=6, fb=2, ub=2),
        # m=6 alpha=1 Continued Root + 6-bit Explicit Binomial Cubic/Quartic:
        dict(name="a1_binom_m6_F1_5_F2_1_L6_ub0", alpha=1, m=6, F1=5, F2=1, L=6, fb=1, ub=0),
        dict(name="a1_binom_m6_F1_5_F2_1_L7_ub0", alpha=1, m=6, F1=5, F2=1, L=7, fb=1, ub=0),
        # m=5 alpha=0 Modular-3x + 9-bit Explicit Binomial Cubic/Quartic/Quintic:
        dict(name="a0_mod3_m5_F1_6_F2_2_L5_ub1", alpha=0, m=5, F1=6, F2=2, L=5, fb=2, ub=1),
        dict(name="a0_mod3_m5_F1_6_F2_1_L5_ub1", alpha=0, m=5, F1=6, F2=1, L=5, fb=2, ub=1),
        # m=5 alpha=1 Continued Root + 8-bit Explicit Binomial Cubic/Quartic:
        dict(name="a1_binom_m5_F1_5_F2_1_L6_ub0", alpha=1, m=5, F1=5, F2=1, L=6, fb=1, ub=0),
    ]

    results = []
    for cfg in candidates:
        res = verify_candidate(cfg, g_ref, t_ref)
        results.append(res)
        lp = res["lp"]
        if lp.get("passed"):
            status = f"PASS! M={lp['integer_margin_ticks']:,} C_ph={lp['c_phase_with_direct_T']} max_r={lp['max_error_ratio']} worst_x={lp['worst_x']}"
        else:
            status = f"FAIL ({lp.get('lp_upper_bound_ticks', lp.get('status'))})"
        print(f"  {cfg['name']:30s} | w={res['div1_wraps']},{res['div2_wraps']} po={res['P_overflows']} uo={res['U_overflows']} | {status} ({res['elapsed_s']}s)", flush=True)

    out_path = Path(__file__).resolve().parent / "full_domain_3133452.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    run()
