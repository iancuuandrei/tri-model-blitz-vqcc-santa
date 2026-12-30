# SPDX-License-Identifier: Apache-2.0
"""Test the precision breakthrough for BOTH a0-MOD3 (m=6 and m=5!) and a1 (m=6 and m=5!):
1. Fix `tapered_odd_div` to actually use all F fractional bits before truncating (sh_rel = sh + F).
2. Test `ho_folded_square_exact` with 1 vs 2 fractional carry-in layers (and half-ULP mod-3x!).
3. Test smooth algebraic binomial cubic/quartic & pre-squaring shear for m=6 AND m=5.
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


def tapered_odd_div_full(Q: np.ndarray, V_in: np.ndarray, m: int, K: int, rows: int, F: int):
    """Exact fusion36-style tapered non-restoring odd division using ALL F fractional wires!
    - For sh + F >= 0 (d shifted by >= -F): 100% EXACT (zero truncation!).
    - For sh + F == -1 (d[0]=1 dropped below -F): cin = sj!
    - For sh + F == -2: cin = d[1]!
    - For sh + F <= -3: allocate no further wires; use adaptive cin = np.where(sj==1, d_m1, d_m2),
      Wait: if we use `ext` at the LAST fractional wire -F (which is allocated lazily at sh = -F+1 or -F):
      Let's compare `mode='exact_F'` (exact down to -F, then unbiased rounding below -F!).
    """
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << F
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        sh = K - j
        tot = sh + F
        if tot >= 0:
            T_val = d << tot
            cin = 0
        elif tot == -1:
            T_val = d >> 1
            cin = sj  # d[0] = 1 at 0.5 ULP
        elif tot == -2:
            T_val = d >> 2
            cin = (d >> 1) & 1
        else:
            rsh = -tot
            T_val = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            cin = np.where(sj == 1, d_m1, d_m2)
        V_next = V - (1 - 2 * sj) * (T_val + cin)
        w_bits = max(2, m + 3 + sh + F)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, V, wraps


def ho_folded_square_precise(T: np.ndarray, T_bits: int, shift_out: int, frac_bits: int = 1):
    """Exact folded bipolar square with `frac_bits` (1 or 2) sub-ULP rounding precision.
    At frac_bits=1: keeps weights >= 2^-1 (single majority carry-in layer, like fusion36).
    At frac_bits=2: keeps weights >= 2^-2 (1 extra low bit, e.g. u_{-1} in mod-3x sandwich).
    Returns integer approximation of (2T + 1)^2 / 2^shift_out (rounded to 2^{-(frac_bits-1)}?
    Actually returns integer in units of 2^0 if frac_bits==1, or in units of 2^-1 if frac_bits==2!).
    """
    Z = [None]
    Z.append((T < 0).astype(np.int64))
    for i in range(2, T_bits + 1):
        Z.append(((~T) >> (T_bits - i)) & 1)
    # Effective shift_out for integer output:
    eff_so = shift_out - (frac_bits - 1)
    top_exp = 2 * T_bits + 2 - eff_so
    const_exact = ((1 << T_bits) - 1) ** 2 / float(1 << eff_so)
    dropped_mean = 0.0
    int_sum = np.zeros(len(T), dtype=np.int64)
    half_sum = np.zeros(len(T), dtype=np.int64)
    for i in range(1, T_bits + 1):
        for j in range(i + 1, T_bits + 1):
            sh = top_exp - i - j
            if sh >= 0:
                int_sum += (Z[i] ^ Z[j]) << sh
            elif sh == -1:
                half_sum += (Z[i] ^ Z[j])
            else:
                dropped_mean += 0.5 * (2.0 ** sh)
    w = int(round(const_exact - dropped_mean + 0.25)) - int_sum - (half_sum >> 1)
    return w


def eval_best(label, q, k, U_raw, m, targ, tol):
    best_rm = 1e9
    best_b = 0
    best_y = None
    for ub in range(-4, 6):
        y, _ = E.main_m(q, U_raw + ub, m)
        w = T.obs_standard(y, k).astype(np.uint64)
        e = ((w << np.uint64(28)) - targ).view(np.int64)
        rm = float(np.max(np.abs(e) / tol))
        if rm < best_rm:
            best_rm = rm
            best_b = ub
            best_y = y
    w = T.obs_standard(best_y, k).astype(np.uint64)
    e = ((w << np.uint64(28)) - targ).view(np.int64)
    m_lp, f_lp, cp = S.quick_lp_check(w, e, tol)
    cp_s = f"{cp:8.3f}" if cp is not None else "    FAIL"
    print(f"{label:56s} | ub={best_b:+d} | max={best_rm:6.4f} | LP_M={m_lp:11d} | {cp_s}", flush=True)


def run():
    xs = E.make_probe_set(60000)
    targ, tol = reference(xs)
    print(f"Probe set: {len(xs)} legal inputs in [4, {E.MAX_X}]", flush=True)

    print("=== CHECKING D0 & P0 ERROR WITH FULL-F `tapered_odd_div_full` ===")
    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)
        c = (2 * q + 1) << (9 - m)
        s_ex = (c * c - n) / (2.0 * c * c)
        D0_ex = -(1 << (5 + m)) * delta / (2 * q + 1)
        P0_ex = (1 << 26) * s_ex
        K1 = 20 - 2 * m
        r1 = 25 - m
        for F1 in (5, 4, 3):
            s1, _, w1 = tapered_odd_div_full(q, delta, m, K=K1, rows=r1, F=F1)
            D = E.div2_dividend_m(s1, r1)
            for F2 in (1, 2):
                z2, _, w2 = tapered_odd_div_full(q, D, m, K=r1 - m - 1, rows=r1 + 1, F=F2)
                P = -(z2[1] << (r1 + 1))
                for j in range(2, r1 + 3):
                    P = P + ((1 - z2[j]) << (r1 + 2 - j))
                print(f"  m={m} F1={F1} F2={F2}: w={w1},{w2} D-Dex=[{(D-D0_ex).min():+6.2f},{(D-D0_ex).max():+6.2f}] (w={((D-D0_ex).max()-(D-D0_ex).min()):.2f}) P-Pex=[{(P-P0_ex).min():+6.2f},{(P-P0_ex).max():+6.2f}] (w={((P-P0_ex).max()-(P-P0_ex).min()):.2f})", flush=True)

    print("\n=== LP SCREEN: FULL-F ALPHA=0 MOD-3x SANDWICH (m=6 AND m=5!) ===")
    print(f"{'Architecture':56s} | ub | max_rt | {'LP_M':11s} | {'C_phase':8s}", flush=True)
    print("-" * 98, flush=True)
    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)
        K1 = 20 - 2 * m
        r1 = 25 - m
        for F1, F2 in [(4, 1), (4, 2), (5, 1), (5, 2), (3, 2)]:
            if m == 5 and F1 == 3:
                continue
            s1, _, w1 = tapered_odd_div_full(q, delta, m, K=K1, rows=r1, F=F1)
            D = E.div2_dividend_m(s1, r1)
            z2, _, w2 = tapered_odd_div_full(q, D, m, K=r1 - m - 1, rows=r1 + 1, F=F2)
            P = -(z2[1] << (r1 + 1))
            for j in range(2, r1 + 3):
                P = P + ((1 - z2[j]) << (r1 + 2 - j))
            P_in = P ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            for shL in ([6, 7] if m == 6 else [5, 6]):
                for fb in (1, 2):
                    if fb == 1 and m == 5 and F1 == 4:
                        continue
                    for ps in (True, False):
                        if ps and m == 5 and fb == 1:
                            continue
                        T_val = P_in >> shL
                        T_bits = (26 - m) - shL
                        while np.any((T_val < -(1 << (T_bits - 1))) | (T_val >= (1 << (T_bits - 1)))):
                            T_bits += 1
                        shift_out = 28 - 2 * shL
                        kt = 6 if m == 6 else 7
                        if ps:
                            mag = np.where(T_val < 0, ~T_val, T_val)
                            sgn = np.where(T_val < 0, -1, 1)
                            sh = max(0, (25 - m - shL) - kt)
                            M = mag >> sh
                            u = (M + 0.5) * (2.0 ** (sh + shL - 26))
                            phi = (5.0 / 6.0) * (u ** 2) + ((10.0 / 9.0) * sgn * (u ** 3) if m == 5 else 0.0)
                            dT = np.rint(phi * (2.0 ** (26 - shL))).astype(np.int64)
                            T_use = np.clip(T_val + dT, -(1 << (T_bits - 1)), (1 << (T_bits - 1)) - 1)
                            q_val = ho_folded_square_precise(T_use, T_bits, shift_out, frac_bits=fb)
                            quad_U = (3 * q_val) if fb == 1 else ((3 * q_val + 1) >> 1)
                            U = 2 * P_in + quad_U
                        else:
                            q_val = ho_folded_square_precise(T_val, T_bits, shift_out, frac_bits=fb)
                            quad_U = (3 * q_val) if fb == 1 else ((3 * q_val + 1) >> 1)
                            cub = S.smooth_poly_cubic(T_val, T_bits, shL, 2.5, 4.375, k_top=kt, linear_interp=(m == 5))
                            if m == 5:
                                sgn = np.where(T_val < 0, -1, 1)
                                mag = np.where(T_val < 0, ~T_val, T_val)
                                sh = max(0, (T_bits - 1) - kt)
                                u = ((mag >> sh) + 0.5) * (2.0 ** (sh + shL - 26))
                                cub = cub + np.rint((1 << 27) * 7.875 * sgn * (u ** 5)).astype(np.int64)
                            U = 2 * P_in + quad_U + cub
                        tag = "SHEAR" if ps else "CUBIC"
                        eval_best(f"a0-MOD3-{tag} m={m} F1={F1} F2={F2} L={shL} fb={fb} k={kt}", q, k, U, m, targ, tol)


if __name__ == "__main__":
    run()
