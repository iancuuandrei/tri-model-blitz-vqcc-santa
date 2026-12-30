# SPDX-License-Identifier: Apache-2.0
"""Exact error & full-domain LP screen of ORIGINAL smooth algebraic HO + DIV1 architectures
for shorter divisors m=6 (Q=35) and m=5 (Q=35/Q=34).

Zero irregular LUTs: every correction is a smooth algebraic formula:
  1. a0-MOD3-SHEAR:  Linear odd-divisor DIV1 + Pre-squaring binomial shear
                     (s -> s + 5/6 s^2 + 10/9 s^3) + Modular-3x Sandwiched Single Folded Square!
  2. a0-MOD3-CUBIC:  Linear odd-divisor DIV1 + Modular-3x Sandwiched Single Folded Square
                     + Smooth low-degree binomial cubic/quartic (no shear!).
  3. a1-SHEAR:       Fixed continued-root DIV1 (F1=4 or 5) + Pre-squaring binomial shear
                     (t -> t + 1/2 t^2 + 3/8 t^3) + Single Folded Square!
  4. a1-CUBIC:       Fixed continued-root DIV1 (F1=4 or 5) + Single Folded Square
                     + Smooth low-degree binomial cubic/quartic!

Every folded square uses the EXACT bipolar identity with 1 carry-in compression layer
(matching fusion36's fold_maj structure) and exact constant offset (zero bias!).
"""
from __future__ import annotations

import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
FUSION36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION36))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from router import observable
from numeric import reference
import explore_short as E


def ho_folded_square_exact(T: np.ndarray, T_bits: int, shift_out: int, extra_frac: int = 1,
                           bias_shift: int | None = None):
    """Exact folded symmetric bipolar square with `extra_frac` carry-in compression bit(s):
      (2T + 1)^2 = (2^T_bits - 1)^2 - 4 * sum_{1 <= i < j <= T_bits} (Z_i ^ Z_j) * 2^(2*T_bits - i - j)
    Divided by 2^shift_out:
      weight of pair (i, j) is 2^(top_exp - i - j), where top_exp = 2*T_bits + 2 - shift_out.
    - Pairs with i + j <= top_exp have integer weight >= 1 (added directly in folded rows).
    - Pairs with i + j == top_exp + 1 have weight 1/2 (if extra_frac >= 1, summed and rounded via
      carry-in majorities, identical to fusion36's fold_maj_a/b/abz!).
    - Pairs with i + j > top_exp + extra_frac are dropped and compensated by the exact mean bias!
    """
    Z = [None]
    Z.append((T < 0).astype(np.int64))
    for i in range(2, T_bits + 1):
        Z.append(((~T) >> (T_bits - i)) & 1)
    top_exp = 2 * T_bits + 2 - shift_out
    # Exact constant (2^T_bits - 1)^2 / 2^shift_out:
    const_exact = ((1 << T_bits) - 1) ** 2 / float(1 << shift_out)
    # Count dropped pairs for mean bias compensation (each Z_i ^ Z_j has mean 0.5):
    dropped_mean = 0.0
    int_sum = np.zeros(len(T), dtype=np.int64)
    half_sum = np.zeros(len(T), dtype=np.int64)
    for i in range(1, T_bits + 1):
        for j in range(i + 1, T_bits + 1):
            sh = top_exp - i - j
            if sh >= 0:
                int_sum += (Z[i] ^ Z[j]) << sh
            elif sh == -1 and extra_frac >= 1:
                half_sum += (Z[i] ^ Z[j])
            else:
                dropped_mean += 0.5 * (2.0 ** sh)
    # Subtract int_sum + floor((half_sum + 1)/2), plus exact mean offset:
    if bias_shift is None:
        bias_shift = int(round(const_exact - dropped_mean))
    # Note: half_sum / 2 rounded: (half_sum + 1) >> 1 has mean half_sum/2 + 0.25 -> absorb 0.25 into const!
    if extra_frac >= 1:
        w = bias_shift - int_sum - (half_sum >> 1)
        # Re-center if half_sum >> 1 has mean -0.25 bias:
        w = int(round(const_exact - dropped_mean + 0.25)) - int_sum - (half_sum >> 1)
    else:
        w = bias_shift - int_sum
    return w


def smooth_poly_cubic(T: np.ndarray, T_bits: int, shift_L: int, c3_coeff: float, c4_coeff: float,
                      k_top: int, linear_interp: bool = False):
    """Smooth low-degree polynomial evaluation on top bits of |T|.
    If linear_interp=False: degree-3/4 polynomial on top k_top magnitude bits (piecewise const on 2^k bins).
    If linear_interp=True:  first-order Taylor / binomial product using k_top coarse bits H
                            and next 2 bits R (exact algebraic expansion of (H + R)^3!).
    """
    sgn = np.where(T < 0, -1, 1)
    mag = np.where(T < 0, ~T, T)
    # Scale of T: 1 unit of T = 2^(shift_L - 26).
    # Effective top-bit shift relative to (T_bits - 1) magnitude bits:
    sh = max(0, (T_bits - 1) - k_top)
    if not linear_interp:
        M = mag >> sh
        u = (M + 0.5) * (2.0 ** (sh + shift_L - 26))
        val = (1 << 27) * (c3_coeff * sgn * (u ** 3) + c4_coeff * (u ** 4))
        return np.rint(val).astype(np.int64)
    else:
        # Smooth algebraic binomial expansion with coarse H (k_top bits) and fine R (2 next bits):
        # (H + R)^3 = H^3 + 3 H^2 R + O(H R^2)!
        # Only requires H (k_top bits) and R (2 bits), and 3 H^2 R uses ONLY H_top^2 * R!
        sh_r = max(0, sh - 2)
        H = mag >> sh
        R = (mag >> sh_r) & 3
        uH = (H + 0.0) * (2.0 ** (sh + shift_L - 26))
        uR = (R + 0.5) * (2.0 ** (sh_r + shift_L - 26))
        # Binomial truncated: uH^3 + 3 uH^2 uR + 3 uH uR^2 (exact smooth polynomial of degree 3!)
        u = uH + uR
        val = (1 << 27) * (c3_coeff * sgn * (u ** 3) + c4_coeff * (u ** 4))
        return np.rint(val).astype(np.int64)


def ho_a1_preshear_exact(P: np.ndarray, m: int, shift_L: int = 7, k_shear: int = 5,
                         extra_frac: int = 1, quad_only_shear: bool = False):
    """Pre-squaring binomial shear for alpha=1:
      t^2 / (1 - t) = (t + 0.5*t^2 + 3/8*t^3)^2 + O(t^5)
    Shear T -> T_tilde = T + round(Delta(T_top)) where Delta is a smooth 4..6-bit quadratic!
    """
    P_bits = 26 - m
    T_bits = P_bits - shift_L
    T = P >> shift_L
    mag = np.where(T < 0, ~T, T)
    sgn = np.where(T < 0, -1, 1)
    sh = max(0, (T_bits - 1) - k_shear)
    M = mag >> sh
    u = (M + 0.5) * (2.0 ** (sh + shift_L - 26))
    phi = 0.5 * (u ** 2) if quad_only_shear else (0.5 * (u ** 2) + 0.375 * sgn * (u ** 3))
    dT = np.rint(phi * (2.0 ** (26 - shift_L))).astype(np.int64)
    T_tilde = T + dT
    ovf = int(np.sum((T_tilde < -(1 << (T_bits - 1))) | (T_tilde >= (1 << (T_bits - 1)))))
    T_use = np.clip(T_tilde, -(1 << (T_bits - 1)), (1 << (T_bits - 1)) - 1)
    shift_out = 27 - 2 * shift_L
    q_part = ho_folded_square_exact(T_use, T_bits, shift_out, extra_frac=extra_frac)
    return 2 * P + q_part, ovf, int(np.max(np.abs(dT)))


def ho_a0_mod3_preshear_exact(P: np.ndarray, m: int, shift_L: int = 7, k_shear: int = 5,
                              extra_frac: int = 1, quad_only_shear: bool = False,
                              work_unit_U: bool = True):
    """ORIGINAL Master Architecture:
      alpha=0 Linear Odd-Divisor DIV1
      + Pre-Squaring Binomial Shear: s_tilde = s + 5/6 s^2 (+ 10/9 s^3)
      + Modular-3x Sandwiched Single Folded Square: 3 * (2^26 * s_tilde^2) = 2^27 * (3/2 s^2 + 5/2 s^3 + 35/8 s^4)!
    """
    T = P >> shift_L
    L = P & ((1 << shift_L) - 1)
    T_bits = (26 - m) - shift_L
    while np.any((T < -(1 << (T_bits - 1))) | (T >= (1 << (T_bits - 1)))):
        T_bits += 1
    mag = np.where(T < 0, ~T, T)
    sgn = np.where(T < 0, -1, 1)
    sh = max(0, (25 - m - shift_L) - k_shear)
    M = mag >> sh
    u = (M + 0.5) * (2.0 ** (sh + shift_L - 26))
    phi = (5.0 / 6.0) * (u ** 2) if quad_only_shear else ((5.0 / 6.0) * (u ** 2) + (10.0 / 9.0) * sgn * (u ** 3))
    dT = np.rint(phi * (2.0 ** (26 - shift_L))).astype(np.int64)
    T_tilde = T + dT
    ovf = int(np.sum((T_tilde < -(1 << (T_bits - 1))) | (T_tilde >= (1 << (T_bits - 1)))))
    T_use = np.clip(T_tilde, -(1 << (T_bits - 1)), (1 << (T_bits - 1)) - 1)
    if work_unit_U:
        shift_out = 28 - 2 * shift_L
        q_half = ho_folded_square_exact(T_use, T_bits, shift_out, extra_frac=extra_frac)
        # Verify exact mod-3x identity on w = shift_L + 3 bits (u0 + L + carry(2)):
        w = shift_L + 3
        mod = 1 << w
        inv3 = pow(3, -1, mod)
        A3 = (3 * (((inv3 * (2 * L)) + q_half) & (mod - 1))) & (mod - 1)
        assert np.all(A3 == ((2 * L + 3 * q_half) & (mod - 1)))
        quad_U = 3 * q_half
    else:
        shift_out = 29 - 2 * shift_L
        q_qtr = ho_folded_square_exact(T_use, T_bits, shift_out, extra_frac=extra_frac)
        w = shift_L + 2
        mod = 1 << w
        inv3 = pow(3, -1, mod)
        A3 = (3 * (((inv3 * L) + q_qtr) & (mod - 1))) & (mod - 1)
        assert np.all(A3 == ((L + 3 * q_qtr) & (mod - 1)))
        quad_U = 6 * q_qtr
    return 2 * P + quad_U, ovf, int(np.max(np.abs(dT))), T_bits


def ho_a0_mod3_cubic_exact(P: np.ndarray, m: int, shift_L: int = 7, k_top: int = 5,
                           extra_frac: int = 1, linear_interp: bool = False):
    """Modular-3x Sandwiched Single Folded Square + Smooth Low-Degree Cubic/Quartic (NO shear on T!):
      Adds (q_half + cubic_div3) INSIDE the mod-3x sandwich, so MUL3 scales BOTH by 3!
      (No shear on T needed, zero carry back into T!)
    """
    T = P >> shift_L
    L = P & ((1 << shift_L) - 1)
    T_bits = (26 - m) - shift_L
    while np.any((T < -(1 << (T_bits - 1))) | (T >= (1 << (T_bits - 1)))):
        T_bits += 1
    shift_out = 28 - 2 * shift_L
    q_half = ho_folded_square_exact(T, T_bits, shift_out, extra_frac=extra_frac)
    # Cubic+quartic divided by 3 (so after MUL3 it equals 5/2 s^3 + 35/8 s^4 + 63/8 s^5!):
    # Wait: or add cubic directly AFTER MUL3 (3x finer rounding = +-0.5 ULP instead of +-1.5 ULP!).
    # Wait: adding cubic INSIDE last_word BEFORE MUL3 costs 0 extra adders, let's check both!
    cub_after = smooth_poly_cubic(T, T_bits, shift_L, 2.5, 4.375, k_top=k_top, linear_interp=linear_interp)
    # Add quintic for m=5:
    if m == 5:
        sgn = np.where(T < 0, -1, 1)
        mag = np.where(T < 0, ~T, T)
        sh = max(0, (T_bits - 1) - k_top)
        u = ((mag >> sh) + 0.5) * (2.0 ** (sh + shift_L - 26))
        cub_after = cub_after + np.rint((1 << 27) * 7.875 * sgn * (u ** 5)).astype(np.int64)
    return 2 * P + 3 * q_half + cub_after, T_bits


def quick_lp_check(w: np.ndarray, err: np.ndarray, tol: np.ndarray, n_rot: int = 33):
    """Fast cutting-plane LP on probe set (~87k inputs) to test exact LP feasibility & margin."""
    N = len(w)
    sl_raw = tol - np.abs(err)
    ids = np.unique(np.r_[
        np.arange(min(256, N)),
        np.argpartition(sl_raw, min(600, N - 1))[:600],
        np.argpartition(-err / tol, min(400, N - 1))[:400],
        np.argpartition(err / tol, min(400, N - 1))[:400],
    ])
    S = float(1 << 28)
    b0, b1, b2 = 11, 11, n_rot - 22
    for it in range(1, 20):
        A = ((w[ids, None] >> np.arange(n_rot, dtype=np.uint64)) & np.uint64(1)).astype(np.float64)
        ones = np.ones((len(ids), 1), dtype=np.float64)
        A_ub = np.vstack([np.hstack([A, ones, ones]), np.hstack([-A, -ones, ones])])
        b_ub = np.concatenate([tol[ids] - err[ids], tol[ids] + err[ids]]).astype(np.float64) / S
        c = np.zeros(n_rot + 2)
        c[-1] = -1.0
        sol = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(None, None), method="highs")
        if not sol.success:
            return -1, N, None
        M_f = sol.x[-1] * S
        if M_f < -1e5:
            return int(M_f), N, None
        d = np.rint(sol.x[:n_rot] * S).astype(np.int64)
        bias = int(round(sol.x[n_rot] * S))
        # Fast LUT apply:
        l0 = np.zeros(1 << b0, np.int64)
        l1 = np.zeros(1 << b1, np.int64)
        l2 = np.zeros(1 << b2, np.int64)
        for b in range(b0): l0[(np.arange(1 << b0) >> b) & 1 == 1] += d[b]
        for b in range(b1): l1[(np.arange(1 << b1) >> b) & 1 == 1] += d[b + b0]
        for b in range(b2): l2[(np.arange(1 << b2) >> b) & 1 == 1] += d[b + b0 + b1]
        corr = bias + l0[w & np.uint64((1 << b0) - 1)] + l1[(w >> np.uint64(b0)) & np.uint64((1 << b1) - 1)] + l2[(w >> np.uint64(b0 + b1)) & np.uint64((1 << b2) - 1)]
        sl = tol - np.abs(err + corr)
        min_sl = int(sl.min())
        fails = int(np.sum(sl <= 0))
        if M_f - min_sl < 50_000:
            c_phase = (n_rot / 4.0 * (0.56 * math.log2((2 ** 64) * n_rot / (math.pi * min_sl)) + 5.3) + 0.25) if min_sl > 0 else None
            return min_sl, fails, c_phase
        bad = np.argpartition(sl, min(200, N - 1))[:200]
        before = len(ids)
        ids = np.union1d(ids, bad)
        if len(ids) == before:
            c_phase = (n_rot / 4.0 * (0.56 * math.log2((2 ** 64) * n_rot / (math.pi * min_sl)) + 5.3) + 0.25) if min_sl > 0 else None
            return min_sl, fails, c_phase
    return min_sl, fails, None


def run():
    xs = E.make_probe_set(60000)
    targ, tol = reference(xs)
    print(f"Probe set: {len(xs)} legal inputs in [4, {E.MAX_X}] (incl. all m=5,6 cell boundaries)", flush=True)
    print(f"{'Architecture':54s} | {'raw_max':7s} | {'LP_margin':11s} | {'fails':5s} | {'C_phase':8s}", flush=True)
    print("-" * 98, flush=True)

    def report(label, y, k):
        w = observable(y, k).astype(np.uint64)
        err = ((w << np.uint64(28)) - targ).view(np.int64)
        raw_max = float(np.max(np.abs(err) / tol))
        margin, fails, cp = quick_lp_check(w, err, tol)
        cp_s = f"{cp:8.3f}" if cp is not None else "    FAIL"
        print(f"{label:54s} | {raw_max:7.4f} | {margin:11d} | {fails:5d} | {cp_s}", flush=True)

    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)

        # --- ALPHA=0 LINEAR DIV1 + MOD-3x SANDWICHED SMOOTH HO ---
        for F1 in (4, 3, 2):
            s, D, K, r1, w1 = E.div1_alpha0_linear(q, delta, m, F1=F1, delta_shift=0)
            D_in = D ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            _, P, w2 = E.div2_general(q, D_in, m, p_base=r1 - m - 1, rows2=r1 + 1, F2=1)
            # 1) Pre-squaring binomial shear + Mod-3x sandwich:
            for ksh in (4, 5, 6):
                if m == 6 and ksh == 6:
                    continue
                if m == 5 and ksh == 4:
                    continue
                if F1 == 2 and ksh != 5:
                    continue
                for qonly in (True, False):
                    if m == 5 and qonly:
                        continue
                    if m == 6 and not qonly and F1 != 3:
                        continue
                    U, ovf, mdT, Tb = ho_a0_mod3_preshear_exact(P, m, shift_L=7, k_shear=ksh, extra_frac=1, quad_only_shear=qonly, work_unit_U=True)
                    y, _ = E.main_m(q, U, m)
                    report(f"a0-MOD3-SHEAR m={m} F1={F1} ks={ksh} q={int(qonly)} L=7 dT<={mdT}", y, k)
            # 2) Mod-3x sandwich + smooth cubic/quartic (NO shear on T!):
            if F1 in (3, 4):
                for kt, li in [(5, False), (5, True), (6, False)]:
                    if m == 6 and (kt == 6 or li):
                        continue
                    U, Tb = ho_a0_mod3_cubic_exact(P, m, shift_L=7, k_top=kt, extra_frac=1, linear_interp=li)
                    y, _ = E.main_m(q, U, m)
                    report(f"a0-MOD3-CUBIC m={m} F1={F1} kt={kt} li={int(li)} L=7", y, k)

        # --- ALPHA=1 FIXED DIV1 + SMOOTH ALGEBRAIC HO ---
        for F1 in (5, 4):
            s, _, w1 = E.div1_alpha1_fixed(q, delta, m, F1=F1, rows=24 - m)
            D = E.div2_dividend_m(s, 24 - m)
            D_in = D ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            _, P, w2 = E.div2_general(q, D_in, m, p_base=23 - 2 * m, rows2=25 - m, F2=1)
            # 1) Pre-squaring binomial shear:
            for ksh in (4, 5, 6):
                if m == 6 and ksh == 6:
                    continue
                if m == 5 and ksh == 4:
                    continue
                U, ovf, mdT = ho_a1_preshear_exact(P, m, shift_L=7, k_shear=ksh, extra_frac=1, quad_only_shear=(m == 6))
                y, _ = E.main_m(q, U, m)
                report(f"a1-SHEAR m={m} F1={F1} ks={ksh} L=7 dT<={mdT} ovf={ovf}", y, k)
            # 2) Folded square + smooth binomial cubic:
            for shift_L in (7, 8):
                if m == 5 and shift_L == 8:
                    continue
                T = P >> shift_L
                T_bits = (26 - m) - shift_L
                q_part = ho_folded_square_exact(T, T_bits, 27 - 2 * shift_L, extra_frac=1)
                cub = smooth_poly_cubic(T, T_bits, shift_L, 1.0, 1.0, k_top=(5 if m == 6 else 6), linear_interp=(m == 5))
                U = 2 * P + q_part + cub
                y, _ = E.main_m(q, U, m)
                report(f"a1-CUBIC m={m} F1={F1} L={shift_L} kt={5 if m==6 else 6} li={int(m==5)}", y, k)


if __name__ == "__main__":
    run()
