# SPDX-License-Identifier: Apache-2.0
"""Test EXACT fusion36-style ext+adapt tapered division in BOTH DIV1_lin (alpha=0) and DIV2,
plus exact smooth algebraic HO (Mod-3x Sandwich + Pre-Shear / Binomial Cubic) for m=6 AND m=5!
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


def tapered_odd_div(Q: np.ndarray, V_in: np.ndarray, m: int, K: int, rows: int, F: int):
    """Exact fusion36-style tapered non-restoring odd division of V_in by d = 2Q + 1!
    Maintains F fractional bits below V_in[0] (in units of 2^-F).
    - While sh >= -(F - 1): exact (zero truncation error; wires -1..-(F-1) allocated lazily!).
    - At sh == -F (1 bit below -(F-1), i.e. 1 bit below active window before allocating wire -F):
        keep p = -(F-1), drop d[0] = 1 -> cin = sj << 1!
    - At sh == -F - 1: keep p = -(F-1), drop d[1], d[0] -> cin = d[1] << 1!
    - At sh == -F - 2: allocate wire -F holding exact `ext = s[j-1] ^ (Q & 1)` (affine!),
        then for all sh <= -F - 2: keep p = -F, `cin = np.where(sj == 1, d_m1, d_m2)`!
    Wait: verify that at F = 1, K = 9, rows = 18, m = 7, this matches fusion36 imodel.div2 BIT-FOR-BIT!
      - sh >= 0 (j=1..9): exact!
      - sh == -1 (j=10): p = 0, cin = sj << 1!
      - sh == -2 (j=11): p = 0, cin = d[1] << 1!
      - sh == -3 (j=12): ext = s[11] ^ (Q & 1), p = -1, cin = np.where(sj==1, d_m1, d_m2)!
      EXACT BIT-FOR-BIT GENERALIZATION OF fusion36 DIV2 TO ANY (m, K, rows, F)!!
    """
    d = 2 * Q + 1
    V = V_in.astype(np.int64) << F
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        sh = K - j  # shift of d relative to V_in[0]
        # Effective shift relative to -(F - 1): sh_rel = sh + (F - 1)
        sh_rel = sh + (F - 1)
        if F == 0:
            if sh >= 0:
                T_val = d << sh
                cin = 0
            else:
                rsh = -sh
                T_val = d >> rsh
                d_m1 = (d >> (rsh - 1)) & 1
                d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
                cin = sj if sh == -1 else np.where(sj == 1, d_m1, d_m2)
            ext = 0
        else:
            if sh_rel >= 0:
                # Exact! (In units of 2^-F, shift is sh + F = sh_rel + 1 >= 1)
                T_val = d << (sh + F)
                cin = 0
                ext = 0
            elif sh_rel == -1:
                # p = -(F-1) (units 2^1 in V), d shifted by -1 below p: drop d[0]=1 -> cin = sj << 1
                T_val = (d >> 1) << 1
                cin = sj << 1
                ext = 0
            elif sh_rel == -2:
                # p = -(F-1), d shifted by -2 below p: cin = d[1] << 1
                T_val = (d >> 2) << 1
                cin = ((d >> 1) & 1) << 1
                ext = 0
            else:
                # p = -F (units 2^0 in V), d shifted by (sh + F) = sh_rel + 1 <= -2 below p:
                rsh = -(sh + F)
                T_val = d >> rsh
                d_m1 = (d >> (rsh - 1)) & 1
                d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
                cin = np.where(sj == 1, d_m1, d_m2)
                ext = (s[j - 1] ^ (Q & 1)) if sh_rel == -3 else 0
        V_next = V + ext - (1 - 2 * sj) * (T_val + cin)
        w_bits = max(2, m + 3 + sh + F)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    return s, V, wraps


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
    print(f"{label:54s} | ub={best_b:+d} | max={best_rm:6.4f} | LP_M={m_lp:11d} | {cp_s}", flush=True)


def run():
    xs = E.make_probe_set(60000)
    targ, tol = reference(xs)
    print(f"Probe set: {len(xs)} legal inputs in [4, {E.MAX_X}]", flush=True)

    print("=== CHECKING D0 & P0 ERROR WITH EXACT fusion36-STYLE `tapered_odd_div` ===")
    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)
        c = (2 * q + 1) << (9 - m)
        s_ex = (c * c - n) / (2.0 * c * c)
        D0_ex = -(1 << (5 + m)) * delta / (2 * q + 1)
        P0_ex = (1 << 26) * s_ex
        K1 = 20 - 2 * m
        r1 = 25 - m
        for F1 in (5, 4, 3):
            s1, _, w1 = tapered_odd_div(q, delta, m, K=K1, rows=r1, F=F1)
            D = E.div2_dividend_m(s1, r1)
            z2, _, w2 = tapered_odd_div(q, D, m, K=r1 - m - 1, rows=r1 + 1, F=1)
            P = -(z2[1] << (r1 + 1))
            for j in range(2, r1 + 3):
                P = P + ((1 - z2[j]) << (r1 + 2 - j))
            print(f"  m={m} F1={F1}: w={w1},{w2} D-Dex=[{(D-D0_ex).min():+6.2f},{(D-D0_ex).max():+6.2f}] (w={((D-D0_ex).max()-(D-D0_ex).min()):.2f}) P-Pex=[{(P-P0_ex).min():+6.2f},{(P-P0_ex).max():+6.2f}] (w={((P-P0_ex).max()-(P-P0_ex).min()):.2f})", flush=True)

    print("\n=== LP SCREEN: EXACT `tapered_odd_div` ALPHA=0 MOD-3x SANDWICH (m=6 & m=5) ===")
    print(f"{'Architecture':54s} | ub | max_rt | {'LP_M':11s} | {'C_phase':8s}", flush=True)
    print("-" * 96, flush=True)
    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)
        K1 = 20 - 2 * m
        r1 = 25 - m
        for F1 in (5, 4, 3):
            if m == 5 and F1 == 3:
                continue
            s1, _, w1 = tapered_odd_div(q, delta, m, K=K1, rows=r1, F=F1)
            D = E.div2_dividend_m(s1, r1)
            z2, _, w2 = tapered_odd_div(q, D, m, K=r1 - m - 1, rows=r1 + 1, F=1)
            P = -(z2[1] << (r1 + 1))
            for j in range(2, r1 + 3):
                P = P + ((1 - z2[j]) << (r1 + 2 - j))
            P_in = P ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            for shL in (5, 6, 7):
                if m == 6 and shL == 5:
                    continue
                if m == 5 and shL == 7:
                    continue
                for ps in (True, False):
                    kt = 6 if m == 6 else 7
                    # Test BOTH exact q_half (extra_frac=1) AND q_half with 1-bit finer shift_out (extra_frac=2 -> exact rounding of q_half!)
                    for ef in (1, 2):
                        if ef == 2 and (F1 == 3 or shL == 7):
                            continue
                        T_val = P_in >> shL
                        L_val = P_in & ((1 << shL) - 1)
                        T_bits = (26 - m) - shL
                        while np.any((T_val < -(1 << (T_bits - 1))) | (T_val >= (1 << (T_bits - 1)))):
                            T_bits += 1
                        shift_out = 28 - 2 * shL
                        if ps:
                            mag = np.where(T_val < 0, ~T_val, T_val)
                            sgn = np.where(T_val < 0, -1, 1)
                            sh = max(0, (25 - m - shL) - kt)
                            M = mag >> sh
                            u = (M + 0.5) * (2.0 ** (sh + shL - 26))
                            phi = (5.0 / 6.0) * (u ** 2) + ((10.0 / 9.0) * sgn * (u ** 3) if m == 5 else 0.0)
                            dT = np.rint(phi * (2.0 ** (26 - shL))).astype(np.int64)
                            T_use = np.clip(T_val + dT, -(1 << (T_bits - 1)), (1 << (T_bits - 1)) - 1)
                            q_half = S.ho_folded_square_exact(T_use, T_bits, shift_out, extra_frac=ef)
                            U = 2 * P_in + 3 * q_half
                        else:
                            q_half = S.ho_folded_square_exact(T_val, T_bits, shift_out, extra_frac=ef)
                            cub = S.smooth_poly_cubic(T_val, T_bits, shL, 2.5, 4.375, k_top=kt, linear_interp=(m == 5))
                            if m == 5:
                                sgn = np.where(T_val < 0, -1, 1)
                                mag = np.where(T_val < 0, ~T_val, T_val)
                                sh = max(0, (T_bits - 1) - kt)
                                u = ((mag >> sh) + 0.5) * (2.0 ** (sh + shL - 26))
                                cub = cub + np.rint((1 << 27) * 7.875 * sgn * (u ** 5)).astype(np.int64)
                            U = 2 * P_in + 3 * q_half + cub
                        tag = "SHEAR" if ps else "CUBIC"
                        eval_best(f"a0-MOD3-{tag} m={m} F1={F1} L={shL} k={kt} ef={ef}", q, k, U, m, targ, tol)


if __name__ == "__main__":
    run()
