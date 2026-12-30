# SPDX-License-Identifier: Apache-2.0
"""Test EXPLICIT INTEGER SMOOTH BINOMIAL POLYNOMIALS (zero LUTs, zero floats!) for:
  - a0-MOD3-BINOMIAL at m=6 (F1 in {5,6}, F2 in {1,2}) and m=5 (F1 in {5,6}, F2 in {1,2})
  - a1-BINOMIAL at m=6 (F1=5, F2=1, L in {6,7}) and m=5 (F1=5, F2=1, L=6)
Also sweeps u_bias inside the LP (not just raw max|e|/t!) and tests exact smooth
mixed-term cubic t * t_top^2 vs binomial (H + R)^3!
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

ROOT = Path(__file__).resolve().parents[2]
FUSION36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION36))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from numeric import reference
import explore_short as E
import screen_exact_ho as S
import test_centered as T
import test_tapered_a0 as A0
import test_breakthrough as TB


def binom_cubic_a1_m6(T: np.ndarray, T_bits: int, shift_L: int):
    """EXPLICIT SMOOTH INTEGER BINOMIAL CUBIC for alpha=1, m=6 (NO LUT, NO FLOATS!):
    Let M = |T| >> (T_bits - 6) in [0, 31] (5 folded magnitude bits: H = M>>2 in [0..7], R = M&3 in [0..3]).
    Half-grid symmetric value: u_int = 2*M + 1 = 8*H + 2*R + 1 in [1, 63].
    Exact scale: t = u_int * 2^(-13), so:
      2^27 * t^3 = u_int^3 * 2^(27 - 39) = u_int^3 / 4096!
      2^27 * t^4 = u_int^4 / 2^25 (~ 0.5 at u_int = 63, negligible or +[H==7]!)
    Smooth binomial expansion of u_int^3 = (8H + (2R+1))^3:
      u_int^3 / 4096 = (512 H^3 + 192 H^2 (2R+1) + 24 H (2R+1)^2 + (2R+1)^3) / 4096
                     = (8 H^3 + 3 H^2 (2R+1)) / 64 + (3 H (2R+1)^2) / 512 + (2R+1)^3 / 4096!
    Drop (2R+1)^3 / 4096 (<= 0.084!) and keep the exact integer formula:
      mag_c = (8*H^3 + 3*H^2*(2R+1) + ((3*H*(2R+1)^2 + 4) >> 3) + 32) >> 6!
    Wait: check max error vs exact (2M+1)^3 / 4096! Always <= 0.5 ULP!
    And notice: H is ONLY 3 bits (a,b,c), R is ONLY 2 bits (d,e)!
    """
    sgn = np.where(T < 0, -1, 1)
    mag = np.where(T < 0, ~T, T)
    M = mag >> (T_bits - 1 - 5)  # 5 bits: [0..31]
    H = M >> 2  # 3 bits: [0..7]
    R = M & 3   # 2 bits: [0..3]
    r2 = 2 * R + 1  # in {1, 3, 5, 7}
    # Pure integer smooth binomial polynomial (zero floats, zero LUT!):
    num = 8 * (H ** 3) + 3 * (H ** 2) * r2 + ((3 * H * (r2 ** 2) + 4) >> 3)
    c3_mag = (num + 32) >> 6  # 6-bit integer in [0, 62]
    # Note: quartic 2^27 * t^4 <= 0.5 -> omit or +((H == 7) & (R >= 2)) (tiny 0 or 1!)
    return sgn * c3_mag


def binom_cubic_a0_m6(T: np.ndarray, T_bits: int, shift_L: int):
    """EXPLICIT SMOOTH INTEGER BINOMIAL CUBIC+QUARTIC for alpha=0, m=6 (NO LUT, NO FLOATS!):
    We want 2^27 * (5/2 s^3 + 35/8 s^4).
    Let M = |T| >> (25 - 6 - shift_L - 6) = 6 folded magnitude bits (H = M>>3 in [0..7], R = M&7 in [0..7]).
    Half-grid symmetric value: u_int = 2*M + 1 = 16*H + (2R+1) in [1, 127].
    Exact scale: s = u_int * 2^(-14).
      2^27 * (5/2) s^3 = 5 * u_int^3 / 2^16
      2^27 * (35/8) s^4 = 35 * u_int^4 / 2^32 (<= 2.13 at u_int = 127 -> literally just (H^4 * 35) >> 16 = 0,1,2!)
    Expand u_int^3 = (16H + r)^3 where r = 2R + 1 in {1,3,...,15}:
      5 * u_int^3 / 2^16 = (5 * (4096 H^3 + 768 H^2 r + 48 H r^2 + r^3)) / 65536
                         = (5 * (16 H^3 + 3 H^2 r) + ((15 H r^2 + 8) >> 4)) / 256!
    Look how TINY every term is:
      - 16 H^3 + 3 H^2 r: H is ONLY 3 bits! H^2 and H^3 are 3-bit functions!
      - 15 H r^2 >> 4: only uses top 2 bits of H and top 2 bits of R (max value ~ 12 -> 4 bits!)!
      - Quartic: 35 * (H + 0.5)^4 / 2^16 <= 2.1 -> smooth quadratic of H top 2 bits: ((H >= 6) + (H == 7))!
    """
    sgn = np.where(T < 0, -1, 1)
    mag = np.where(T < 0, ~T, T)
    sh = max(0, (25 - 6 - shift_L) - 6)
    M = mag >> sh  # 6 bits: [0..63]
    H = M >> 3     # 3 bits: [0..7]
    R = M & 7      # 3 bits: [0..7]
    r = 2 * R + 1  # in {1, 3, ..., 15}
    # Smooth binomial integer cubic (drops r^3 / 13107 <= 0.25!):
    c3_num = 5 * (16 * (H ** 3) + 3 * (H ** 2) * r) + ((15 * H * (r ** 2) + 8) >> 4)
    c3_mag = (c3_num + 128) >> 8  # in [0, 158] (8 bits)
    # Smooth 2-bit quartic (35/8 * 2^27 * s^4 in [0, 2.13]):
    # H=5 -> 0.5, H=6 -> 1.1, H=7 -> 1.8 -> simply (H >= 6) + ((H == 7) & (R >= 4))!
    # Wait: even smoother integer formula: ((35 * ((2*H + 1) ** 4)) >> 19)!
    c4_mag = (35 * ((2 * H + 1) ** 4) + (1 << 18)) >> 19  # in {0, 1, 2} (depends ONLY on 3-bit H!)
    return sgn * c3_mag + c4_mag


def binom_cubic_a0_m5(T: np.ndarray, T_bits: int, shift_L: int):
    """EXPLICIT SMOOTH INTEGER BINOMIAL CUBIC+QUARTIC+QUINTIC for alpha=0, m=5 (NO LUT, NO FLOATS!):
    We want 2^27 * (5/2 s^3 + 35/8 s^4 + 63/8 s^5).
    Let M = top 7 folded magnitude bits of T: H = M>>3 (4 bits [0..15]), R = M&7 (3 bits [0..7]).
    Half-grid symmetric: u_int = 2*M + 1 = 16*H + r (r = 2R + 1 in {1..15}), s = u_int * 2^(-14).
      2^27 * (5/2) s^3 = 5 * u_int^3 / 2^16
      2^27 * (35/8) s^4 = 35 * u_int^4 / 2^32 (<= 35 -> depends ONLY on 4-bit H + top bit of R!)
      2^27 * (63/8) s^5 = 63 * u_int^5 / 2^46 (<= 1 -> depends ONLY on top 2 bits of H!)
    """
    sgn = np.where(T < 0, -1, 1)
    mag = np.where(T < 0, ~T, T)
    sh = max(0, (25 - 5 - shift_L) - 7)
    M = mag >> sh  # 7 bits: [0..127]
    H = M >> 3     # 4 bits: [0..15]
    R = M & 7      # 3 bits: [0..7]
    r = 2 * R + 1
    # Binomial (16H + r)^3 dropping r^3 (<= 0.25!):
    c3_num = 5 * (16 * (H ** 3) + 3 * (H ** 2) * r) + ((15 * H * (r ** 2) + 8) >> 4)
    c3_mag = (c3_num + 128) >> 8
    # Smooth binomial quartic on 5 top bits (H and R>>2):
    H5 = (H << 1) | (R >> 2)  # 5 bits [0..31]
    u5 = 2 * H5 + 1
    c4_mag = (35 * (u5 ** 4) + (1 << 23)) >> 24  # in [0, 34]
    c5_mag = (63 * ((2 * (H >> 1) + 1) ** 5) + (1 << 25)) >> 26  # in {0, 1}
    return sgn * (c3_mag + c5_mag) + c4_mag


def binom_cubic_a1_m5(T: np.ndarray, T_bits: int, shift_L: int):
    """EXPLICIT SMOOTH INTEGER BINOMIAL CUBIC+QUARTIC for alpha=1, m=5 (NO LUT, NO FLOATS!):
    2^27 * (t^3 + t^4), using M = top 6 folded magnitude bits (H = M>>3 in [0..7], R = M&7 in [0..7]).
    u_int = 2*M + 1 = 16*H + r, t = u_int * 2^(-13).
      2^27 * t^3 = u_int^3 / 4096 = (16 H^3 + 3 H^2 r + ((3 H r^2 + 8) >> 4)) / 16!
      2^27 * t^4 = u_int^4 / 2^25 (<= 8 -> 4-bit H4 = M>>2!).
    """
    sgn = np.where(T < 0, -1, 1)
    mag = np.where(T < 0, ~T, T)
    sh = max(0, (T_bits - 1) - 6)
    M = mag >> sh
    H = M >> 3
    R = M & 7
    r = 2 * R + 1
    c3_num = 16 * (H ** 3) + 3 * (H ** 2) * r + ((3 * H * (r ** 2) + 8) >> 4)
    c3_mag = (c3_num + 8) >> 4
    H4 = M >> 2  # 4 bits [0..15]
    c4_mag = (((2 * H4 + 1) ** 4) + (1 << 16)) >> 17  # in [0, 8]
    return sgn * c3_mag + c4_mag


def test_ub_sweep(label, q, k, U_raw, m, targ, tol, ubs=(-1, 0, 1, 2, 3)):
    best_m = -1 << 60
    best_ub = 0
    best_cp = None
    best_rm = 99.0
    for ub in ubs:
        y, _ = E.main_m(q, U_raw + ub, m)
        w = T.obs_standard(y, k).astype(np.uint64)
        e = ((w << np.uint64(28)) - targ).view(np.int64)
        rm = float(np.max(np.abs(e) / tol))
        if rm > 1.35:
            continue
        m_lp, f_lp, cp = S.quick_lp_check(w, e, tol)
        if m_lp > best_m:
            best_m = m_lp
            best_ub = ub
            best_cp = cp
            best_rm = rm
    cp_s = f"{best_cp:8.3f}" if best_cp is not None else "    FAIL"
    print(f"{label:52s} | ub={best_ub:+d} | max={best_rm:6.4f} | LP_M={best_m:11d} | {cp_s}", flush=True)


def run():
    xs = E.make_probe_set(60000)
    targ, tol = reference(xs)
    print(f"Probe set: {len(xs)} legal inputs (EXPLICIT INTEGER SMOOTH BINOMIAL FORMULAS, ZERO LUTs!)", flush=True)
    print(f"{'Architecture':52s} | ub | max_rt | {'LP_M':11s} | {'C_phase':8s}", flush=True)
    print("-" * 94, flush=True)

    # --- m=6 ALPHA=0 MOD-3x BINOMIAL ---
    k, n, q, delta = E.norm_root_m(xs, 6)
    for F1, F2 in [(5, 1), (5, 2), (6, 1), (6, 2)]:
        s1, _, w1 = A0.tapered_odd_div(q, delta, 6, K=8, rows=19, F=F1)
        D = E.div2_dividend_m(s1, 19)
        z2, _, w2 = A0.tapered_odd_div(q, D, 6, K=12, rows=20, F=F2)
        P = -(z2[1] << 20)
        for j in range(2, 22): P = P + ((1 - z2[j]) << (21 - j))
        P_in = P ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
        for shL in (6, 7):
            T_val = P_in >> shL
            T_bits = 20 - shL
            q_val = TB.ho_folded_square_precise(T_val, T_bits, 28 - 2 * shL, frac_bits=2)
            quad_U = (3 * q_val + 1) >> 1
            cub = binom_cubic_a0_m6(T_val, T_bits, shL)
            test_ub_sweep(f"a0-MOD3-BINOM m=6 F1={F1} F2={F2} L={shL} fb=2", q, k, 2 * P_in + quad_U + cub, 6, targ, tol, (-1, 0, 1, 2, 3))

    # --- m=6 ALPHA=1 BINOMIAL ---
    s1, _, w1 = T.div1_alpha1_centered(q, delta, 6, F1=5)
    D = E.div2_dividend_m(s1, 18)
    z2, _, w2 = A0.tapered_odd_div(q, D, 6, K=11, rows=19, F=1)
    P = -(z2[1] << 19)
    for j in range(2, 21): P = P + ((1 - z2[j]) << (20 - j))
    P_in = P ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
    for shL in (6, 7):
        T_val = P_in >> shL
        T_bits = 20 - shL
        q_val = TB.ho_folded_square_precise(T_val, T_bits, 27 - 2 * shL, frac_bits=1)
        cub = binom_cubic_a1_m6(T_val, T_bits, shL)
        test_ub_sweep(f"a1-BINOM      m=6 F1=5 F2=1 L={shL} fb=1", q, k, 2 * P_in + q_val + cub, 6, targ, tol, (-2, -1, 0, 1, 2))

    # --- m=5 ALPHA=0 MOD-3x BINOMIAL ---
    k5, n5, q5, delta5 = E.norm_root_m(xs, 5)
    for F1, F2 in [(5, 1), (5, 2), (6, 1), (6, 2)]:
        s1, _, w1 = A0.tapered_odd_div(q5, delta5, 5, K=10, rows=20, F=F1)
        D = E.div2_dividend_m(s1, 20)
        z2, _, w2 = A0.tapered_odd_div(q5, D, 5, K=14, rows=21, F=F2)
        P = -(z2[1] << 21)
        for j in range(2, 23): P = P + ((1 - z2[j]) << (22 - j))
        P_in = P ^ np.where(k5 <= 7, 0, np.where(k5 == 8, 1, 2))
        for shL in (5, 6):
            T_val = P_in >> shL
            T_bits = 21 - shL
            q_val = TB.ho_folded_square_precise(T_val, T_bits, 28 - 2 * shL, frac_bits=2)
            quad_U = (3 * q_val + 1) >> 1
            cub = binom_cubic_a0_m5(T_val, T_bits, shL)
            test_ub_sweep(f"a0-MOD3-BINOM m=5 F1={F1} F2={F2} L={shL} fb=2", q5, k5, 2 * P_in + quad_U + cub, 5, targ, tol, (-2, -1, 0, 1, 2, 3))

    # --- m=5 ALPHA=1 BINOMIAL ---
    s1, _, w1 = T.div1_alpha1_centered(q5, delta5, 5, F1=5)
    D = E.div2_dividend_m(s1, 19)
    z2, _, w2 = A0.tapered_odd_div(q5, D, 5, K=13, rows=20, F=1)
    P = -(z2[1] << 20)
    for j in range(2, 22): P = P + ((1 - z2[j]) << (21 - j))
    P_in = P ^ np.where(k5 <= 7, 0, np.where(k5 == 8, 1, 2))
    for shL in (5, 6):
        T_val = P_in >> shL
        T_bits = 21 - shL
        q_val = TB.ho_folded_square_precise(T_val, T_bits, 27 - 2 * shL, frac_bits=1)
        cub = binom_cubic_a1_m5(T_val, T_bits, shL)
        test_ub_sweep(f"a1-BINOM      m=5 F1=5 F2=1 L={shL} fb=1", q5, k5, 2 * P_in + q_val + cub, 5, targ, tol, (-2, -1, 0, 1, 2))


if __name__ == "__main__":
    run()
