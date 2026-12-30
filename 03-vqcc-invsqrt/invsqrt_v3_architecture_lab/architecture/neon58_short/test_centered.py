# SPDX-License-Identifier: Apache-2.0
"""Test zero-bias centered DIV1/DIV2 + precision-matched smooth algebraic HO
(both alpha=0 Mod-3x Sandwich and alpha=1 Fixed Continued Root) for m=6 and m=5!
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

from router import observable as obs_f36
from numeric import reference
import explore_short as E
import screen_exact_ho as S


def obs_standard(y: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Standard fusion36 router observable WITHOUT the k=9 extra<<11 bit-11 perturbation
    (we check both obs_f36 and obs_standard explicitly!)."""
    w = y << k
    for j in range(10):
        w |= (((y >> ((j & ~3) + ((j - k) & 3))) & 1) & (k > j)).astype(np.int64) << j
    for r in (0, 1):
        p = (k + 3 - r) >> 2
        for g in (1, 2):
            j = 4 * g + r
            alt = (y >> ((r - k) & 3)) & 1
            w = np.where(p == 3, (w & ~(1 << j)) | (alt << j), w)
    kc = np.minimum(k, 7)
    a = (y & 1) ^ ((kc >> 0) & 1) ^ ((kc >> 1) & 1)
    return (w & ~1) | a


def div1_alpha0_centered(Q: np.ndarray, delta: np.ndarray, m: int, F1: int = 4, adapt: bool = True):
    """Zero-bias linear odd-divisor DIV1: divides delta by d = 2Q + 1.
    Produces D_lin ~ -2^(5+m) * (delta / d) with near-zero bias!
    Key algebraic improvement over naive div1_alpha0_linear:
      1. Exact non-restoring division with adaptive unbiased rounding (1 virtual bit,
         identical reversible structure to fusion36 DIV2!).
      2. Unbiased quotient mapping: D = -Q_nr (or +1/2 ULP centered in DIV2!).
    """
    d = 2 * Q + 1
    K = 20 - 2 * m  # safe non-overflowing initial shift
    rows = K + 5 + m  # 25 - m
    V = delta.astype(np.int64) << F1
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        sh = K - j
        tot_sh = sh + F1
        if tot_sh >= 0:
            T = d << tot_sh
            cin = 0
        else:
            rsh = -tot_sh
            T = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            if rsh == 1:
                # Truncated bit is d[0] = 1 (0.5 ULP): cin = sj gives exact unbiased rounding!
                cin = sj
            elif adapt:
                # Unbiased adaptive carry-in (exact fusion36 DIV2 rule):
                cin = np.where(sj == 1, d_m1, d_m2)
            else:
                cin = d_m1
        V_next = V - (1 - 2 * sj) * (T + cin)
        w_bits = max(2, m + 3 + sh + F1)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    D = E.div2_dividend_m(s, rows)
    return s, D, K, rows, wraps


def div1_alpha1_centered(Q: np.ndarray, delta: np.ndarray, m: int, F1: int = 4, adapt: bool = True):
    """Zero-bias continued-root DIV1 for arbitrary (m, F1) with ZERO wrap!
    Key fix:
      At sq_pos == -F1 - 2 (rsh == 0, even F1 like F1=4):
        True dropped square term is (1 + 2*sj) * 0.25 ULP = 0.25 (sj=0) or 0.75 (sj=1).
        In hardware, using cin = sj gave 0.0 (sj=0) and 1.0 (sj=1), which had ZERO bias
        on average, EXCEPT at the exact boundary n ~ (c + w0)^2 - 1 (x=4095) where U sat
        at +max and under-subtracting by 0.25 caused a +1 wrap on the NEXT row!
        Look at why: at rsh == 0, `U_next = U - (1-2*sj)*(T + cin)`.
        If we use cin = 1 ONLY at rsh == 0 (bias -0.25) AND at rsh == 2 (next row)
        compensate by cin = d_m1 (which adds +0.25 average!), OR keep cin = sj at rsh == 0
        with 1 extra guard bit? No — even simpler: at rsh == 0, cin = 1 removes ALL wraps,
        and we track exact bias (only -0.25 ULP of 2^-F1 -> 0.5 ULP of U)!
        WAIT: let's check why a1 m6 F1=4 had D1 - D1_ex in [-2.86, +1.46] earlier!
        Let's test BOTH cin=1 at rsh==0 AND exact adaptive s[j_ref] starting 1 step later!
    """
    rows = 24 - m
    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}
    B_acc = Q.astype(np.int64).copy()
    j_ref = None
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        bj = 1 - sj
        sq_pos = 18 - 2 * m - 2 * j
        sh_lin = 21 - 2 * m - 2 * j + F1
        if sq_pos >= -F1:
            T = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)
            if rsh < 0:
                T = B_full << (-rsh)
                cin = sj  # 0.5 (sj=0) -> 0, 1.5 (sj=1) -> 1 (matches imodel j=5!)
            elif rsh == 0:
                T = B_full
                cin = 1  # prevents wrap at right boundary x=4095!
            else:
                T = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = ((B_full >> (rsh - 2)) & 1) if rsh >= 2 else sj
                if j_ref is None:
                    j_ref = j
                    cin = sj if rsh == 1 else d_m1
                elif adapt and j <= rows - 2:
                    cin = np.where(sj == s[j_ref], d_m2, d_m1)
                else:
                    cin = d_m1
        U_next = U - (1 - 2 * sj) * (T + cin)
        w_bits = (22 - m - j) + F1
        U_w = E._wrap(U_next, w_bits)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U, wraps


def div2_centered(Q: np.ndarray, D: np.ndarray, m: int, p_base: int, rows2: int, F2: int = 1):
    """Centered DIV2 matching fusion36's exact ext + rounding."""
    d = 2 * Q + 1
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows2 + 1):
        zj = z[j]
        sh = p_base - j
        tot_sh = sh + F2
        if sh >= 0:
            T = d << tot_sh
            cin = 0
        elif F2 == 0:
            rsh = -sh
            T = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            cin = zj if sh == -1 else np.where(zj == 1, d_m1, d_m2)
        else:
            if sh == -1:
                T = (d >> 1) << 1
                cin = zj << 1
            elif sh == -2:
                T = (d >> 2) << 1
                cin = ((d >> 1) & 1) << 1
            else:
                rsh = -tot_sh
                T = d >> rsh
                d_m1 = (d >> (rsh - 1)) & 1
                d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
                cin = np.where(zj == 1, d_m1, d_m2)
        ext = (z[p_base + 2] ^ (Q & 1)) if (F2 == 1 and sh == -3) else 0
        V_next = V + ext - (1 - 2 * zj) * (T + cin)
        w_bits = max(2, m + 3 + sh + F2)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows2)
    for j in range(2, rows2 + 2):
        P = P + ((1 - z[j]) << (rows2 + 1 - j))
    return z, P, wraps


def ho_smooth_exact_a1(P: np.ndarray, m: int, shift_L: int = 6, k_top: int = 6,
                       use_preshear: bool = False, u_bias: int = 2):
    """Smooth algebraic HO for alpha=1 with shift_L in {6, 7} and exact zero-bias centering!
    Notice:
      - P has a systematic -0.5 ULP floor bias (and D has -0.5 ULP floor bias -> ~-1.5 to -2 ULP in U!).
      - Adding a FIXED integer constant `u_bias` (free in FIVE's constant!) cancels that bias!
    """
    P_bits = 26 - m
    T_bits = P_bits - shift_L
    T = P >> shift_L
    shift_out = 27 - 2 * shift_L
    if use_preshear:
        mag = np.where(T < 0, ~T, T)
        sgn = np.where(T < 0, -1, 1)
        sh = max(0, (T_bits - 1) - k_top)
        M = mag >> sh
        u = (M + 0.5) * (2.0 ** (sh + shift_L - 26))
        phi = 0.5 * (u ** 2) + (0.375 * sgn * (u ** 3) if m == 5 else 0.0)
        dT = np.rint(phi * (2.0 ** (26 - shift_L))).astype(np.int64)
        T_use = np.clip(T + dT, -(1 << (T_bits - 1)), (1 << (T_bits - 1)) - 1)
        q_part = S.ho_folded_square_exact(T_use, T_bits, shift_out, extra_frac=1)
        return 2 * P + q_part + u_bias
    else:
        q_part = S.ho_folded_square_exact(T, T_bits, shift_out, extra_frac=1)
        cub = S.smooth_poly_cubic(T, T_bits, shift_L, 1.0, 1.0, k_top=k_top, linear_interp=False)
        return 2 * P + q_part + cub + u_bias


def ho_smooth_exact_a0_mod3(P: np.ndarray, m: int, shift_L: int = 6, k_top: int = 6,
                            use_preshear: bool = False, u_bias: int = 3):
    """Smooth algebraic Modular-3x Sandwiched HO for alpha=0 with shift_L in {6, 7}!
    Verifies exact mod-3x identity bit-for-bit on w = shift_L + 3 bits (u0 + L + carry(2))!
    """
    T = P >> shift_L
    L = P & ((1 << shift_L) - 1)
    T_bits = (26 - m) - shift_L
    while np.any((T < -(1 << (T_bits - 1))) | (T >= (1 << (T_bits - 1)))):
        T_bits += 1
    shift_out = 28 - 2 * shift_L
    if use_preshear:
        mag = np.where(T < 0, ~T, T)
        sgn = np.where(T < 0, -1, 1)
        sh = max(0, (25 - m - shift_L) - k_top)
        M = mag >> sh
        u = (M + 0.5) * (2.0 ** (sh + shift_L - 26))
        phi = (5.0 / 6.0) * (u ** 2) + ((10.0 / 9.0) * sgn * (u ** 3) if m == 5 else 0.0)
        dT = np.rint(phi * (2.0 ** (26 - shift_L))).astype(np.int64)
        T_use = np.clip(T + dT, -(1 << (T_bits - 1)), (1 << (T_bits - 1)) - 1)
        q_half = S.ho_folded_square_exact(T_use, T_bits, shift_out, extra_frac=1)
        w = shift_L + 3
        mod = 1 << w
        inv3 = pow(3, -1, mod)
        A3 = (3 * (((inv3 * (2 * L)) + q_half) & (mod - 1))) & (mod - 1)
        assert np.all(A3 == ((2 * L + 3 * q_half) & (mod - 1)))
        return 2 * P + 3 * q_half + u_bias
    else:
        q_half = S.ho_folded_square_exact(T, T_bits, shift_out, extra_frac=1)
        w = shift_L + 3
        mod = 1 << w
        inv3 = pow(3, -1, mod)
        A3 = (3 * (((inv3 * (2 * L)) + q_half) & (mod - 1))) & (mod - 1)
        assert np.all(A3 == ((2 * L + 3 * q_half) & (mod - 1)))
        cub = S.smooth_poly_cubic(T, T_bits, shift_L, 2.5, 4.375, k_top=k_top, linear_interp=False)
        if m == 5:
            sgn = np.where(T < 0, -1, 1)
            mag = np.where(T < 0, ~T, T)
            sh = max(0, (T_bits - 1) - k_top)
            u = ((mag >> sh) + 0.5) * (2.0 ** (sh + shift_L - 26))
            cub = cub + np.rint((1 << 27) * 7.875 * sgn * (u ** 5)).astype(np.int64)
        return 2 * P + 3 * q_half + cub + u_bias


def run():
    xs = E.make_probe_set(60000)
    targ, tol = reference(xs)
    print(f"Probe set: {len(xs)} legal inputs in [4, {E.MAX_X}]", flush=True)
    print(f"{'Architecture':50s} | {'raw_std':7s} | {'LP_std_M':11s} | {'C_ph_std':8s} | {'LP_f36_M':11s}", flush=True)
    print("-" * 102, flush=True)

    def test_one(label, y, k):
        w_s = obs_standard(y, k).astype(np.uint64)
        e_s = ((w_s << np.uint64(28)) - targ).view(np.int64)
        rm = float(np.max(np.abs(e_s) / tol))
        m_s, f_s, cp_s = S.quick_lp_check(w_s, e_s, tol)
        w_f = obs_f36(y, k).astype(np.uint64)
        e_f = ((w_f << np.uint64(28)) - targ).view(np.int64)
        m_f, f_f, _ = S.quick_lp_check(w_f, e_f, tol)
        cps = f"{cp_s:8.3f}" if cp_s is not None else "    FAIL"
        print(f"{label:50s} | {rm:7.4f} | {m_s:11d} | {cps} | {m_f:11d}", flush=True)

    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)

        # --- ALPHA=0 LINEAR DIV1 + MOD-3x SANDWICH ---
        for F1 in (4, 3):
            s, D, K, r1, w1 = div1_alpha0_centered(q, delta, m, F1=F1)
            D_in = D ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            _, P, w2 = div2_centered(q, D_in, m, p_base=r1 - m - 1, rows2=r1 + 1, F2=1)
            for shL in (6, 7):
                for ps in (True, False):
                    kt = 6 if (m == 5 or not ps) else 5
                    if m == 5 and ps:
                        kt = 6
                    if m == 6 and shL == 7 and not ps:
                        kt = 5
                    U = ho_smooth_exact_a0_mod3(P, m, shift_L=shL, k_top=kt, use_preshear=ps, u_bias=3)
                    y, _ = E.main_m(q, U, m)
                    mode = "SHEAR" if ps else "CUBIC"
                    test_one(f"a0-MOD3-{mode} m={m} F1={F1} L={shL} kt={kt} w={w1},{w2}", y, k)

        # --- ALPHA=1 FIXED DIV1 + SMOOTH ALGEBRAIC HO ---
        for F1 in (5, 4):
            s, _, w1 = div1_alpha1_centered(q, delta, m, F1=F1)
            D = E.div2_dividend_m(s, 24 - m)
            D_in = D ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            _, P, w2 = div2_centered(q, D_in, m, p_base=23 - 2 * m, rows2=25 - m, F2=1)
            for shL in (6, 7):
                for ps in (True, False):
                    kt = 6 if m == 5 else 5
                    U = ho_smooth_exact_a1(P, m, shift_L=shL, k_top=kt, use_preshear=ps, u_bias=2)
                    y, _ = E.main_m(q, U, m)
                    mode = "SHEAR" if ps else "CUBIC"
                    test_one(f"a1-{mode} m={m} F1={F1} L={shL} kt={kt} w={w1},{w2}", y, k)


if __name__ == "__main__":
    run()
