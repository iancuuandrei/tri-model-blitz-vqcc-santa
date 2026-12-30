# SPDX-License-Identifier: Apache-2.0
"""Track B Breakthrough: Fit & verify a ZERO-LUT custom L=8 (B=12, C in [0, 16]) cubic
against ALL 3,133,452 inputs on f5_aall (763.75 T) and f5_aall_f22 (~775 T)!

Step 1: Compute exact per-bin feasible interval [bin_lo(T8), bin_hi(T8)] on ALL 3,133,452 inputs.
Step 2: Diagnose exact error of folded_square_trunc(D=16, 17, 18, keep_half=True/False) + 4q_2and
        against [bin_lo(T8), bin_hi(T8)].
Step 3: Fit custom L=8 cubics directly to maximize min_T8 slack inside [bin_lo(T8), bin_hi(T8)]:
        - 4q_2and_L8 (EXACT SAME 2-AND hardware structure as 4q_2and: 4 quarters on z10,z9, linear in Z!)
        - 4q_3and_L8 (4 quarters with finer slope/intercept)
        - 8q_L8 (8 octants on z10,z9,z8: linear in Z!)
        - Also check sq_trunc D=16 vs D=17 vs D=18 (note: at B=12, sq(Z) is ONLY 11-bit squaring!)
Step 4: Run FULL 3,133,452-input relaxed LP + physical CNOT tap verification (verify_sweet_spots_v2)!
"""
from __future__ import annotations

import os
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
import time
import warnings
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
for _p in (ARCH/"council58", ARCH/"council58/engine", ARCH/"council58/engine/vendor",
           ARCH/"neon58_short", ARCH/"o35_curve", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import explore_short as E
import test_centered as T
from short_parity import lp, apply, objective, N, S
from round_lp import fit as round_lp_fit, analyze
from short_body import inputs as body_inputs
from screen_v2 import z_bits, folded_square_trunc
from verify_full_domain_taps import eval_cubic_unclamped, check_backend_scale, batches, BASE_CFG

ref = np.load(ARCH / "council58/base.npy", mmap_mode="r")
L = 8; B = 12; half_n = 1 << (B - 1); so = 27 - 2 * L  # so = 11
tg = np.arange(-half_n, half_n, dtype=np.int64)
Zg = z_bits(tg, B)  # 4096 values in [-4095, +4095], odd


def get_exact_bin_bounds(path):
    """Exact feasible even-integer f_even(T8) interval [bin_lo, bin_hi] over ALL 3,133,452 inputs."""
    db = np.load(path, mmap_mode="r")
    p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
    sq_g, _, _ = folded_square_trunc(Zg, B, so, 16, keep_half=True)
    c3_g = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
    f_init = (sq_g + c3_g) & ~1
    uA = np.clip(2 * p + f_init[(p >> L) + half_n], -(1 << 20), (1 << 20) - 4)
    wA = np.empty(N, np.int64); wB = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = uA[sl]
        yA, _ = E.main_m(qs, us, 6); wA[sl] = T.obs_standard(yA, ks)
        yB, _ = E.main_m(qs, us + 16, 6); wB[sl] = T.obs_standard(yB, ks)
    eA = ((wA.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(wA, BASE_CFG["delta"])
    eB = ((wB.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) + apply(wB, BASE_CFG["delta"])
    slope = (eB - eA).astype(np.float64) / 16.0
    tol = ref["tol"].astype(np.float64)
    u_star = uA.astype(np.float64) - eA.astype(np.float64) / slope
    rad = tol / np.abs(slope)
    f_lo = u_star - 2.0 * p - rad - 1.0
    f_hi = u_star - 2.0 * p + rad
    T8 = (p >> L) + half_n
    bin_lo = np.full(1 << B, -1e18)
    bin_hi = np.full(1 << B, +1e18)
    np.maximum.at(bin_lo, T8, f_lo)
    np.minimum.at(bin_hi, T8, f_hi)
    valid = bin_lo > -1e17
    return p, q, k, bin_lo, bin_hi, valid


def fit_pwl_lp(sq_g, bin_lo, bin_hi, valid, n_seg=4, z_scale_shift=9, sym_odd=True):
    """LP to fit a piecewise-linear function c(Z) on n_seg equal segments of Z in [0, 4096)
    (extended odd-symmetrically to Z < 0 if sym_odd else independent 2*n_seg segments)
    such that sq_g + c(Z) maximizes min_T8 slack inside [bin_lo, bin_hi].
    Returns continuous & integer-quantized c(Z) and exact min slack!
    """
    # Note: Z in [-4095, +4095], Z = 2*T + 1.
    # Let's index segments of Z in [-4096, 4096):
    # If sym_odd: c(-Z) = -c(Z) + bias, where for Z > 0, seg = Z >> (12 - log2(n_seg)),
    # local coord x_loc = (Z - seg_start) / 2^z_scale_shift (or just Z / 2^z_scale_shift).
    idx = np.flatnonzero(valid)
    Z_val = (2 * tg + 1).astype(np.float64)
    Zv = Z_val[idx]
    lo_v = bin_lo[idx] - sq_g[idx].astype(np.float64)
    hi_v = bin_hi[idx] - sq_g[idx].astype(np.float64)
    sgn = np.where(Zv >= 0, 1.0, -1.0)
    Za = np.abs(Zv)
    seg_w = 4096 // n_seg
    seg = np.minimum((Za // seg_w).astype(np.int64), n_seg - 1)
    # Build design matrix A:
    if sym_odd:
        # 2*n_seg + 1 params: [a_0..a_{n-1}, b_0..b_{n-1}, const_bias]
        # c(Z) = bias + sgn * (a_s * (|Z|/2^z_scale_shift) + b_s)
        n_par = 2 * n_seg + 1
        Phi = np.zeros((len(idx), n_par))
        for s in range(n_seg):
            m = (seg == s)
            Phi[m, s] = sgn[m] * (Za[m] / (1 << z_scale_shift))
            Phi[m, n_seg + s] = sgn[m]
        Phi[:, 2 * n_seg] = 1.0
    else:
        # Separate pos & neg: 2 * 2 * n_seg params
        n_par = 4 * n_seg
        Phi = np.zeros((len(idx), n_par))
        for side in (0, 1):
            for s in range(n_seg):
                m = (seg == s) & ((Zv >= 0) if side == 0 else (Zv < 0))
                base = side * 2 * n_seg
                Phi[m, base + s] = Zv[m] / (1 << z_scale_shift)
                Phi[m, base + n_seg + s] = 1.0
    # Maximize t s.t. lo_v + t <= Phi @ theta <= hi_v - t
    # Vars: [theta (n_par), t (1)] -> minimize -t
    c_obj = np.zeros(n_par + 1); c_obj[-1] = -1.0
    A_ub = np.vstack([
        np.hstack([Phi, np.ones((len(idx), 1))]),
        np.hstack([-Phi, np.ones((len(idx), 1))]),
    ])
    b_ub = np.concatenate([hi_v, -lo_v])
    bounds = [(-1000, 1000)] * n_par + [(-100, 100)]
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    theta = res.x[:-1]; t_opt = float(res.x[-1])
    # Evaluate on full Z_val
    sgn_f = np.where(Z_val >= 0, 1.0, -1.0)
    Za_f = np.abs(Z_val)
    seg_f = np.minimum((Za_f // seg_w).astype(np.int64), n_seg - 1)
    Phi_f = np.zeros((len(Z_val), n_par))
    if sym_odd:
        for s in range(n_seg):
            m = (seg_f == s)
            Phi_f[m, s] = sgn_f[m] * (Za_f[m] / (1 << z_scale_shift))
            Phi_f[m, n_seg + s] = sgn_f[m]
        Phi_f[:, 2 * n_seg] = 1.0
    else:
        for side in (0, 1):
            for s in range(n_seg):
                m = (seg_f == s) & ((Z_val >= 0) if side == 0 else (Z_val < 0))
                base = side * 2 * n_seg
                Phi_f[m, base + s] = Z_val[m] / (1 << z_scale_shift)
                Phi_f[m, base + n_seg + s] = 1.0
    c_cont = Phi_f @ theta
    return t_opt, theta, c_cont


def fit_hw_4q_2and_L8(sq_g, bin_lo, bin_hi, valid, slope_shift=8):
    """Fit exact hardware-realizable 2-AND 4-quarter cubic at L=8:
    Quarter bits of |T8| (11-bit magnitude m = T8 ^ sign):
      q1 = m[10] (bit 10), q0 = m[9] (bit 9), tail r = m[8:0] (9 bits, 0..511)!
    Notice:
      - Q0 (q1=0, q0=0): slope a0, intercept b0 (typically a0=0, b0=0!)
      - Q1 (q1=0, q0=1): slope a1, intercept b1
      - Q2 (q1=1, q0=0): slope a2, intercept b2
      - Q3 (q1=1, q0=1): slope a3, intercept b3
    AND let's also allow a global linear term k_lin * T8 (0 ANDs! just bit-shift add into H!)
    and global even offset ub!
    Test exact integer-quantized slopes (power-of-2 / 2-term CSD -> tiny adder cost!).
    """
    m_abs = np.where(tg >= 0, tg, -1 - tg)  # 11-bit 1's complement magnitude in 0..2047!
    sgn = np.where(tg >= 0, 1, -1)
    q_idx = m_abs >> 9          # 0, 1, 2, 3 (uses top 2 bits of m_abs!)
    rem = m_abs & 511           # 0..511
    # Test exact LP on (a0..a3, b0..b3, bias) with feature rem / 2^slope_shift:
    idx = np.flatnonzero(valid)
    lo_v = bin_lo[idx] - sq_g[idx].astype(np.float64)
    hi_v = bin_hi[idx] - sq_g[idx].astype(np.float64)
    Phi = np.zeros((len(idx), 9))
    for qi in range(4):
        mk = (q_idx[idx] == qi)
        Phi[mk, qi] = sgn[idx[mk]] * (rem[idx[mk]] / float(1 << slope_shift))
        Phi[mk, 4 + qi] = sgn[idx[mk]]
    Phi[:, 8] = 1.0
    c_obj = np.zeros(10); c_obj[-1] = -1.0
    A_ub = np.vstack([
        np.hstack([Phi, np.ones((len(idx), 1))]),
        np.hstack([-Phi, np.ones((len(idx), 1))]),
    ])
    b_ub = np.concatenate([hi_v, -lo_v])
    res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(-500, 500)]*9 + [(-100, 100)], method="highs")
    th = res.x[:-1]; slk = float(res.x[-1])
    # Quantize to nearest integers (and check exact integer rounding!)
    a_int = np.round(th[:4]).astype(np.int64)
    b_int = np.round(th[4:8]).astype(np.int64)
    bias_int = int(np.round(th[8]))
    # Compute exact integer c3 on all 4096 bins using >> slope_shift
    mag = (a_int[q_idx] * rem) >> slope_shift
    c_int = sgn * (mag + b_int[q_idx]) + bias_int
    # Try bias_int + {-2,-1,0,1,2} to maximize exact even-rounded slack!
    best_ev = (-1e9, None, None)
    for dbias in (-2, -1, 0, 1, 2):
        fe = (sq_g + c_int + dbias) & ~1
        s_lo = fe[idx] - bin_lo[idx]
        s_hi = bin_hi[idx] - fe[idx]
        ms = float(min(s_lo.min(), s_hi.min()))
        if ms > best_ev[0]:
            best_ev = (ms, dbias, fe)
    return slk, th, a_int, b_int, bias_int, best_ev


def test_full_l8_taps(label, db_arr, p, q, k, fe):
    t_all = (p >> L) + half_n
    u_raw = 2 * p + fe[t_all]
    ovf = int(np.sum((u_raw < -(1 << 20)) | (u_raw > (1 << 20) - 2)))
    if ovf > 0:
        fe = fe.copy()
        pmax_bin = np.full(1 << B, -(1 << 30), dtype=np.int64)
        np.maximum.at(pmax_bin, t_all, p)
        cap_bin = ((1 << 20) - 2) - 2 * pmax_bin
        fe = np.minimum(fe, cap_bin & ~1)
        u_raw = 2 * p + fe[t_all]
        ovf = int(np.sum((u_raw < -(1 << 20)) | (u_raw > (1 << 20) - 2)))
    old = (p >> L) & 1
    H_real = (fe >> 1)[t_all]
    C_real = ((p & ((1 << L) - 1)) + H_real) >> L
    w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
    for sl in batches():
        qs = q[sl]; ks = k[sl]; us = u_raw[sl]
        y0, _ = E.main_m(qs, us, 6); w0[sl] = T.obs_standard(y0, ks)
        y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T.obs_standard(y1, ks)
    e0 = ((w0.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    e1 = ((w1.astype(np.uint64) << 28) - ref["ref"]).view(np.int64)
    sol, both = round_lp_fit([w0, w1], [e0, e1], ref["tol"], BASE_CFG, allow=True, mask=0)
    m_rel = int(sol["margin"])
    if m_rel <= 0:
        print(f"  [REL_FAIL] {label:32s} | ovf={ovf} H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | rel={m_rel:+12,d}", flush=True)
        return
    # Full physical CNOT taps!
    mins = both.min(0); lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    if len(order_all) > 4000:
        ix = ix[order_all[:4000]]; order = np.arange(len(ix))
    else:
        order = order_all
    keys, A_mat = body_inputs(db_arr[ix], u_raw[ix])
    target = both[:, ix].argmax(0) ^ old[ix]
    lo_b = 0; hi_b = len(order) + 1
    while hi_b - lo_b > 1:
        mid = (lo_b + hi_b) // 2
        if analyze(A_mat[order[:mid]], target[order[:mid]])[1] is not None: lo_b = mid
        else: hi_b = mid
    lim_adj = int(mins[ix[order[lo_b]]]) if lo_b < len(order) else lim
    t0_sub = order[mins[ix[order]] < lim_adj]
    rank, s_mask, null = analyze(A_mat[t0_sub], target[t0_sub])
    for nv in sorted(null, key=lambda z: z.bit_count()):
        if (s_mask ^ nv).bit_count() < s_mask.bit_count(): s_mask ^= nv
    used_idx = [i for i in range(len(keys)) if (s_mask >> i) & 1]
    decision = old.copy()
    if used_idx:
        for sl in batches():
            _, A1 = body_inputs(db_arr[sl], u_raw[sl])
            decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
    w_fin = np.where(decision, w1, w0)
    final_fit = lp(w_fin, sol, ref, 0)
    m_fin = final_fit.get("margin", -1)
    if m_fin > 0 and final_fit.get("failures", 1) == 0:
        ph = float(final_fit["phase"])
        y255, r255 = E.main_m(q[:255], u_raw[:255] | decision[:255], 6)
        sc_rank, _ = check_backend_scale(q[:255], k[:255], y255, r255)
        f_par_g = fe + (tg & 1)
        step_T = 1 << (L + 1)
        min_sep = int(np.min((step_T * tg + f_par_g)[2:] - (step_T * tg + f_par_g)[:-2]))
        inj = (min_sep > step_T - 2)
        print(f"  [PASS_L8!] {label:32s} | H=[{int(H_real.min())},{int(H_real.max())}] C=[{int(C_real.min())},{int(C_real.max())}] | rel={m_rel/1e6:+.2f}M fin={m_fin/1e6:+.2f}M | ph={ph:.3f} T | inj={inj} sc={sc_rank} ntaps={len(used_idx)}", flush=True)
    else:
        print(f"  [TAP_FAIL] {label:32s} | rel={m_rel/1e6:+.2f}M fin={final_fit.get('negative_screen', m_fin)}", flush=True)


for name, path in [
    ("f5_aall",     HERE / "p_f5_aall_d2base.npy"),
    ("f5_aall_f22", HERE / "p_f5_aall_f22.npy"),
    ("f5_a17",      HERE / "p_f5_a17_d2base.npy"),
]:
    print("\n" + "=" * 95)
    print(f"L=8 (B=12) ANALYSIS FOR {name}")
    print("=" * 95, flush=True)
    db_arr = np.load(path, mmap_mode="r")
    p, q, k, bin_lo, bin_hi, valid = get_exact_bin_bounds(path)
    idx = np.flatnonzero(valid)
    print(f"  Active bins: {len(idx)}/{1<<B} | min(bin_hi-bin_lo) = {(bin_hi[idx]-bin_lo[idx]).min():+.3f} U", flush=True)

    # Check exact smooth f_ex(T8) and various folded_square_trunc D values!
    for D_sq, kh in [(16, True), (16, False), (17, True), (18, True), (24, True)]:
        sq_g, _, _ = folded_square_trunc(Zg, B, so, D_sq, keep_half=kh)
        c3_old = np.minimum(eval_cubic_unclamped(Zg, "4q_2and"), 60)
        fe_old = (sq_g + c3_old + 1) & ~1
        slk_old = min((fe_old[idx] - bin_lo[idx]).min(), (bin_hi[idx] - fe_old[idx]).min())
        s4, th4, c4 = fit_pwl_lp(sq_g, bin_lo, bin_hi, valid, n_seg=4, z_scale_shift=8, sym_odd=True)
        s8, th8, c8 = fit_pwl_lp(sq_g, bin_lo, bin_hi, valid, n_seg=8, z_scale_shift=8, sym_odd=True)
        s4a, _, c4a = fit_pwl_lp(sq_g, bin_lo, bin_hi, valid, n_seg=4, z_scale_shift=8, sym_odd=False)
        print(f"  sq(D={D_sq:2d},kh={str(kh):5s}): old_4q2and={slk_old:+.3f}U | LP_4q_odd={s4:+.3f}U | LP_8q_odd={s8:+.3f}U | LP_4q_asym={s4a:+.3f}U", flush=True)
        if D_sq in (16, 17, 18) and kh:
            for sh in (7, 8, 9):
                slk_hw, th_hw, ai, bi, bi0, (ms_ev, db, fe_hw) = fit_hw_4q_2and_L8(sq_g, bin_lo, bin_hi, valid, slope_shift=sh)
                if ms_ev > -0.3:
                    print(f"    HW 4q (D={D_sq},sh={sh}): cont={slk_hw:+.3f}U, even_int={ms_ev:+.3f}U | a={ai.tolist()} b={bi.tolist()} bias={bi0+db}", flush=True)
                if ms_ev > 0.0:
                    test_full_l8_taps(f"{name}_D{D_sq}_4q_sh{sh}", db_arr, p, q, k, fe_hw)
            fe_8q = (sq_g + np.round(c8).astype(np.int64)) & ~1
            if min((fe_8q[idx] - bin_lo[idx]).min(), (bin_hi[idx] - fe_8q[idx]).min()) > 0.0:
                test_full_l8_taps(f"{name}_D{D_sq}_8q_odd_LP", db_arr, p, q, k, fe_8q)
            fe_4a = (sq_g + np.round(c4a).astype(np.int64)) & ~1
            if min((fe_4a[idx] - bin_lo[idx]).min(), (bin_hi[idx] - fe_4a[idx]).min()) > 0.0:
                test_full_l8_taps(f"{name}_D{D_sq}_4q_asym_LP", db_arr, p, q, k, fe_4a)
