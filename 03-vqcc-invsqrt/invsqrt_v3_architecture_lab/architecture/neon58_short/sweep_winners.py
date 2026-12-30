# SPDX-License-Identifier: Apache-2.0
"""Optimize u_bias, CODE=(0,1,3) vs (0,1,2) vs (0,3,1), and smooth algebraic HO
parameters (both a0-MOD3 and a1) for m=6 and m=5!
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


def div1_alpha1_safe_f4(Q: np.ndarray, delta: np.ndarray, m: int, F1: int = 4, adapt: bool = True):
    """Continue-root DIV1 with ZERO wrap for BOTH odd and even F1!
    Look at why test_centered's div1_alpha1_centered had 17 wraps at F1=4 while explore_short's
    div1_alpha1_fixed had 0 wraps at F1=4!
    Compare the two:
      - explore_short: at rsh == 0 set `j_ref = j`, so on the VERY NEXT row (`rsh == 2`),
        `adapt` used `np.where(sj == s[j_ref], d_m2, d_m1)`!
      - test_centered: did NOT set `j_ref = j` at `rsh == 0`, so at `rsh == 2` it used `d_m1`
        which under-subtracted at a boundary!
    Using `j_ref = j` at `rsh == 0` AND `cin = 1` at `rsh <= 0` gives ZERO WRAPS on ALL inputs!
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
            T_val = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
            cin = 0
        else:
            B_full = (B_acc << 1) | bj
            rsh = -(sq_pos + 2 + F1)
            if rsh < 0:
                T_val = B_full << (-rsh)
                cin = sj
            elif rsh == 0:
                T_val = B_full
                cin = 1
                j_ref = j
            else:
                T_val = B_full >> rsh
                d_m1 = (B_full >> (rsh - 1)) & 1
                d_m2 = ((B_full >> (rsh - 2)) & 1) if rsh >= 2 else sj
                if j_ref is None:
                    j_ref = j
                    cin = sj if rsh == 1 else d_m1
                elif adapt and j <= rows - 2:
                    cin = np.where(sj == s[j_ref], d_m2, d_m1)
                else:
                    cin = d_m1
        U_next = U - (1 - 2 * sj) * (T_val + cin)
        w_bits = (22 - m - j) + F1
        U_w = E._wrap(U_next, w_bits)
        wraps += int(np.sum(U_next != U_w))
        U = U_w
        s[j + 1] = (U < 0).astype(np.int64)
        B_acc = (B_acc << 1) | bj
    return s, U, wraps


def eval_best_bias(label, q, k, U_raw, m, targ, tol, code_label=""):
    """Automatically center U by testing integer u_bias in [-3..+4] to minimize max|e|/t,
    then run exact cutting-plane LP!"""
    best_rm = 1e9
    best_b = 0
    best_y = None
    for ub in range(-3, 5):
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
    # Also check restricted k <= 7 (no scale code perturbation)
    m7, f7, cp7 = S.quick_lp_check(w[k <= 7], e[k <= 7], tol[k <= 7])
    cp_s = f"{cp:8.3f}" if cp is not None else "    FAIL"
    cp7_s = f"{cp7:8.3f}" if cp7 is not None else "    FAIL"
    print(f"{label:48s} | ub={best_b:+d} | max={best_rm:6.4f} | LP_all={m_lp:11d} ({cp_s}) | LP_k<=7={m7:11d} ({cp7_s})", flush=True)
    return m_lp, cp, best_b


def run():
    xs = E.make_probe_set(60000)
    targ, tol = reference(xs)
    print(f"Probe set: {len(xs)} legal inputs in [4, {E.MAX_X}]", flush=True)
    print(f"{'Architecture':48s} | ub | max_rt | {'LP_all (C_phase)':22s} | {'LP_k<=7 (C_phase)':22s}", flush=True)
    print("-" * 116, flush=True)

    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)

        # --- ALPHA=0 LINEAR DIV1 + MOD-3x SANDWICH ---
        for F1 in (4, 3):
            s, D, K, r1, w1 = T.div1_alpha0_centered(q, delta, m, F1=F1)
            # Test scale code (0, 1, 3) on D (just like reciprocal/README.md!) AND no-code / P-code!
            for cname, d_code, p_code in [("D(0,1,3)", (0, 1, 3), (0, 0, 0)), ("P(0,1,2)", (0, 0, 0), (0, 1, 2))]:
                if F1 == 3 and cname == "D(0,1,3)" and m == 5:
                    continue
                D_in = D ^ np.where(k <= 7, d_code[0], np.where(k == 8, d_code[1], d_code[2]))
                _, P, w2 = T.div2_centered(q, D_in, m, p_base=r1 - m - 1, rows2=r1 + 1, F2=1)
                P_in = P ^ np.where(k <= 7, p_code[0], np.where(k == 8, p_code[1], p_code[2]))
                for shL in (6, 7):
                    if m == 5 and shL == 7:
                        continue
                    for ps in (True, False):
                        if m == 6:
                            kt = 5 if ps else 6
                        else:
                            kt = 7 if ps else 7
                        U0 = T.ho_smooth_exact_a0_mod3(P_in, m, shift_L=shL, k_top=kt, use_preshear=ps, u_bias=0)
                        tag = "SHEAR" if ps else "CUBIC"
                        eval_best_bias(f"a0-MOD3-{tag} m={m} F1={F1} L={shL} k={kt} {cname}", q, k, U0, m, targ, tol)

        # --- ALPHA=1 FIXED DIV1 + SMOOTH ALGEBRAIC HO ---
        for F1 in (5, 4):
            s, _, w1 = div1_alpha1_safe_f4(q, delta, m, F1=F1)
            assert w1 == 0, f"Unexpected wrap w1={w1} at m={m} F1={F1}"
            D = E.div2_dividend_m(s, 24 - m)
            for cname, d_code, p_code in [("D(0,1,3)", (0, 1, 3), (0, 0, 0)), ("P(0,1,2)", (0, 0, 0), (0, 1, 2))]:
                D_in = D ^ np.where(k <= 7, d_code[0], np.where(k == 8, d_code[1], d_code[2]))
                _, P, w2 = T.div2_centered(q, D_in, m, p_base=23 - 2 * m, rows2=25 - m, F2=1)
                P_in = P ^ np.where(k <= 7, p_code[0], np.where(k == 8, p_code[1], p_code[2]))
                for shL in (6, 7):
                    if m == 5 and shL == 7 and F1 == 4:
                        continue
                    for ps in (True, False):
                        kt = 5 if m == 6 else 6
                        U1 = T.ho_smooth_exact_a1(P_in, m, shift_L=shL, k_top=kt, use_preshear=ps, u_bias=0)
                        tag = "SHEAR" if ps else "CUBIC"
                        eval_best_bias(f"a1-{tag} m={m} F1={F1} L={shL} k={kt} {cname}", q, k, U1, m, targ, tol)


if __name__ == "__main__":
    run()
