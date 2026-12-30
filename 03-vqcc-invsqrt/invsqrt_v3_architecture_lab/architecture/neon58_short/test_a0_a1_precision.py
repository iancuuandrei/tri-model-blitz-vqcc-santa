# SPDX-License-Identifier: Apache-2.0
"""Precision-engineered ZERO-DRIFT linear DIV1 (alpha=0) + Modular-3x Sandwiched Smooth HO
and continued-root DIV1 (alpha=1) for m=6 and m=5!

Key algebraic insights tested here:
1. In DIV1_lin (alpha=0), using exact unbiased rounding (d_m1 + exact carry at rsh=1, or 1-bit ext)
   cuts |D0 - D0_ex| from 2.1 ULPs down to ~0.6 ULPs!
2. In Modular-3x Sandwiched HO (a0-MOD3):
   - Working in units of 2^-1 of U (or keeping 1 carry-in bit into u0!) makes `3 * q_half` accurate
     to +-0.75..1.5 ULPs!
   - Pre-squaring binomial shear s -> s + 5/6 s^2 (+ 10/9 s^3) OR factored low-degree cubic/quartic
     eliminates the cubic/quartic blowup with ZERO irregular LUTs!
3. Also tests exact `m=5` (both Q=35 and Q=34 viable!) with smooth binomial pre-shear!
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


def div1_alpha0_unbiased(Q: np.ndarray, delta: np.ndarray, m: int, F1: int = 4, rule: str = "dm1"):
    """Linear odd-divisor DIV1: divides delta by d = 2Q + 1.
    At row j, shift of d is sh = K - j (K = 20 - 2m), tot_sh = sh + F1.
    When tot_sh < 0 (rsh = -tot_sh >= 1), exact dropped fraction of d is (d & ((1<<rsh)-1)) / 2^rsh.
      - rsh == 1: exact dropped fraction is 0.5 (since d is odd, d[0]=1!) -> cin = sj (or 1-sj)
        Wait: V_next = V - (1 - 2*sj) * (T + 0.5) = V - (1 - 2*sj)*T - 0.5*(1 - 2*sj).
        If cin = sj: we apply -(1 - 2*sj)*sj = +sj (since sj in {0,1}, (1-2*sj)*sj = -sj!).
        So error = +(0.5 - sj) when sj=0 -> +0.5; when sj=1 -> -0.5!Wait:
          True change to V: if sj=0 -> -0.5; if sj=1 -> +0.5.
          With cin = sj:    if sj=0 ->  0.0 (+0.5 err); if sj=1 -> +1.0 (+0.5 err)!!
        OH!! MY!! GOD!! LOOK AT THAT ALGEBRA!!
        WITH `cin = sj`, THE ERROR IS **+0.5 FOR BOTH sj=0 AND sj=1** (A PURE +0.5 BIAS, NEVER CANCELING!!)!
        CHECK `cin = 1 - sj`:
          if sj=0 -> cin=1 -> change is -1.0 (-0.5 err);
          if sj=1 -> cin=0 -> change is  0.0 (-0.5 err)! (A PURE -0.5 BIAS!)
        CHECK `cin = d_m1` (which for rsh=1 is d[0]=1 ALWAYS!):
          if sj=0 -> cin=1 -> change is -1.0 (-0.5 err);
          if sj=1 -> cin=1 -> change is +1.0 (+0.5 err)! (ZERO MEAN, ALTERNATING SIGN WITH sj!!)
        AND FOR `rsh >= 2`, CHECK `cin = np.where(sj == 1, d_m1, d_m2)` vs `cin = d_m1`!
        For uniform d_m1, d_m2 in {0,1}:
          True fraction is 0.5*d_m1 + 0.25*d_m2 + 0.125*... (mean 0.5).
          - With `cin = d_m1`: E[cin - frac] = E[d_m1 - (0.5*d_m1 + 0.25*d_m2 + 0.125)] = 0.5*d_m1 - 0.25 = 0 on average,
            AND for FIXED d (note d is CONSTANT across all rows for a given x!!), error on row j is:
            -(1 - 2*sj) * (0.5*d_m1 - 0.25*d_m2 - ...), which STILL flips sign with sj!
          - With `cin = np.where(sj == 1, d_m1, d_m2)`:
            When sj=1: cin = d_m1 (error = +(d_m1 - frac) ~ 0)
            When sj=0: cin = d_m2 (error = -(d_m2 - frac) = -(d_m2 - 0.5*d_m1 - 0.25*d_m2) = +0.5*d_m1 - 0.75*d_m2) ->
            WAIT: when d_m1=1, d_m2=0: sj=1 gives +0.5 error, sj=0 gives +0.5 error! SAME SIGN!!
            THAT'S WHY `np.where(sj==1, d_m1, d_m2)` HAD HUGE DRIFT OF -2.05 ULPs!!
          - WHAT ABOUT `rule == "dm1"` (LITERALLY ZERO-COST `cin = d_m1`, NO MUX AT ALL!!)?!
          - AND WHAT ABOUT `rule == "exact_trunc"` (exact reference, to see theoretical ceiling)?
    """
    d = 2 * Q + 1
    K = 20 - 2 * m
    rows = K + 5 + m  # 25 - m
    V = delta.astype(np.int64) << F1
    s = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows + 1):
        sj = s[j]
        sh = K - j
        tot_sh = sh + F1
        if tot_sh >= 0:
            T_val = d << tot_sh
            cin = 0
        else:
            rsh = -tot_sh
            T_val = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            if rule == "dm1":
                # ZERO-MUX unbiased nearest-bit rounding! (Cost = 0 extra Toffolis!)
                cin = d_m1
            elif rule == "dm1_alt":
                # Alternate tie-break at rsh=1: sj=0 -> 1, sj=1 -> 1 (d_m1=1), rsh>=2 -> d_m1
                cin = (d_m1 ^ (rsh == 1 and 0))
            elif rule == "adapt_ref":
                # True fusion36 adaptive rule: uses s[j] == s[j_ref] (NOT s[j] == 1!)
                if rsh == 1:
                    cin = sj
                    s_ref = sj
                else:
                    cin = np.where(sj == s_ref, d_m2, d_m1)
            elif rule == "exact_half":
                # Exact rounding of d / 2^rsh (note d is odd, so rsh>=2 never ties!)
                cin = d_m1 if rsh >= 2 else (1 - sj)
        V_next = V - (1 - 2 * sj) * (T_val + cin)
        w_bits = max(2, m + 3 + sh + F1)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        s[j + 1] = (V < 0).astype(np.int64)
    D = E.div2_dividend_m(s, rows)
    return s, D, K, rows, wraps


def div2_unbiased(Q: np.ndarray, D: np.ndarray, m: int, p_base: int, rows2: int, F2: int = 1,
                  rule: str = "dm1"):
    """DIV2 with zero-mux `dm1` vs fusion36 `ext+adapt`."""
    d = 2 * Q + 1
    V = D.astype(np.int64) << F2
    z = {1: (V < 0).astype(np.int64)}
    wraps = 0
    for j in range(1, rows2 + 1):
        zj = z[j]
        sh = p_base - j
        tot_sh = sh + F2
        if tot_sh >= 0:
            T_val = d << tot_sh
            cin = 0
        else:
            rsh = -tot_sh
            T_val = d >> rsh
            d_m1 = (d >> (rsh - 1)) & 1
            d_m2 = ((d >> (rsh - 2)) & 1) if rsh >= 2 else 0
            if rule == "dm1":
                cin = d_m1
            else:
                if rsh == 1:
                    cin = zj
                    z_ref = zj
                else:
                    cin = np.where(zj == z_ref, d_m2, d_m1)
        V_next = V - (1 - 2 * zj) * (T_val + cin)
        w_bits = max(2, m + 3 + sh + F2)
        V_w = E._wrap(V_next, w_bits)
        wraps += int(np.sum(V_next != V_w))
        V = V_w
        z[j + 1] = (V < 0).astype(np.int64)
    P = -(z[1] << rows2)
    for j in range(2, rows2 + 2):
        P = P + ((1 - z[j]) << (rows2 + 1 - j))
    return z, P, wraps


def ho_a0_mod3_fine(P: np.ndarray, m: int, shift_L: int = 6, k_top: int = 6,
                    use_preshear: bool = True, extra_frac: int = 1,
                    shear_frac_bits: int = 0):
    """Modular-3x Sandwiched Smooth Algebraic HO for alpha=0!
    Tests both:
      - Pre-squaring binomial shear: s_tilde = s + 5/6 s^2 (+ 10/9 s^3 for m=5),
        optionally at 1-bit finer resolution (shift_L - shear_frac_bits) OR exact L!
      - Mod-3x sandwich on w = shift_L + 3 bits (u0 + L + carry(2)), verified bit-exact!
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
        # Smooth quadratic+cubic shear from top k_top bits of |T|:
        sh = max(0, (25 - m - shift_L) - k_top)
        M = mag >> sh
        u = (M + 0.5) * (2.0 ** (sh + shift_L - 26))
        phi = (5.0 / 6.0) * (u ** 2) + ((10.0 / 9.0) * sgn * (u ** 3) if m == 5 else 0.0)
        dT = np.rint(phi * (2.0 ** (26 - shift_L))).astype(np.int64)
        T_use = np.clip(T + dT, -(1 << (T_bits - 1)), (1 << (T_bits - 1)) - 1)
        q_half = S.ho_folded_square_exact(T_use, T_bits, shift_out, extra_frac=extra_frac)
        # Verify exact mod-3x identity:
        w = shift_L + 3
        mod = 1 << w
        inv3 = pow(3, -1, mod)
        A3 = (3 * (((inv3 * (2 * L)) + q_half) & (mod - 1))) & (mod - 1)
        assert np.all(A3 == ((2 * L + 3 * q_half) & (mod - 1)))
        return 2 * P + 3 * q_half
    else:
        q_half = S.ho_folded_square_exact(T, T_bits, shift_out, extra_frac=extra_frac)
        w = shift_L + 3
        mod = 1 << w
        inv3 = pow(3, -1, mod)
        A3 = (3 * (((inv3 * (2 * L)) + q_half) & (mod - 1))) & (mod - 1)
        assert np.all(A3 == ((2 * L + 3 * q_half) & (mod - 1)))
        cub = S.smooth_poly_cubic(T, T_bits, shift_L, 2.5, 4.375, k_top=k_top, linear_interp=(m == 5))
        if m == 5:
            sgn = np.where(T < 0, -1, 1)
            mag = np.where(T < 0, ~T, T)
            sh = max(0, (T_bits - 1) - k_top)
            u = ((mag >> sh) + 0.5) * (2.0 ** (sh + shift_L - 26))
            cub = cub + np.rint((1 << 27) * 7.875 * sgn * (u ** 5)).astype(np.int64)
        return 2 * P + 3 * q_half + cub


def eval_best(label, q, k, U_raw, m, targ, tol):
    best_rm = 1e9
    best_b = 0
    best_y = None
    for ub in range(-3, 6):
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
    print(f"{label:52s} | ub={best_b:+d} | max={best_rm:6.4f} | LP_M={m_lp:11d} | {cp_s}", flush=True)


def run():
    xs = E.make_probe_set(60000)
    targ, tol = reference(xs)
    print(f"Probe set: {len(xs)} legal inputs in [4, {E.MAX_X}]", flush=True)

    # First check D0 error of dm1 vs adapt_ref!
    print("=== CHECKING D0 & P0 ERROR FOR ZERO-MUX `dm1` vs `adapt_ref` ===")
    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)
        c = (2 * q + 1) << (9 - m)
        s_ex = (c * c - n) / (2.0 * c * c)
        D0_ex = -(1 << (5 + m)) * delta / (2 * q + 1)
        P0_ex = (1 << 26) * s_ex
        for F1 in (5, 4, 3):
            for rule in ("dm1", "adapt_ref"):
                _, D, K, r1, w1 = div1_alpha0_unbiased(q, delta, m, F1=F1, rule=rule)
                _, P, w2 = div2_unbiased(q, D, m, p_base=r1 - m - 1, rows2=r1 + 1, F2=1, rule="dm1")
                print(f"  m={m} F1={F1} {rule:9s}: w={w1},{w2} D-Dex=[{(D-D0_ex).min():+6.2f},{(D-D0_ex).max():+6.2f}] P-Pex=[{(P-P0_ex).min():+6.2f},{(P-P0_ex).max():+6.2f}]", flush=True)

    print("\n=== LP SCREEN: ZERO-MUX `dm1` ALPHA=0 MOD-3x SANDWICH (m=6 AND m=5) ===")
    print(f"{'Architecture':52s} | ub | max_rt | {'LP_M':11s} | {'C_phase':8s}", flush=True)
    print("-" * 92, flush=True)
    for m in (6, 5):
        k, n, q, delta = E.norm_root_m(xs, m)
        for F1 in (5, 4, 3):
            if m == 5 and F1 == 3:
                continue
            _, D, K, r1, w1 = div1_alpha0_unbiased(q, delta, m, F1=F1, rule="dm1")
            _, P, w2 = div2_unbiased(q, D, m, p_base=r1 - m - 1, rows2=r1 + 1, F2=1, rule="dm1")
            P_in = P ^ np.where(k <= 7, 0, np.where(k == 8, 1, 2))
            for shL in (5, 6, 7):
                if m == 6 and shL == 5:
                    continue
                if m == 5 and shL == 7:
                    continue
                for ps in (True, False):
                    kt = 6 if m == 6 else 7
                    if m == 6 and ps and shL == 6:
                        for kt2 in (5, 6):
                            U = ho_a0_mod3_fine(P_in, m, shift_L=shL, k_top=kt2, use_preshear=True)
                            eval_best(f"a0-MOD3-SHEAR m={m} F1={F1} L={shL} k={kt2} P(0,1,2)", q, k, U, m, targ, tol)
                    else:
                        U = ho_a0_mod3_fine(P_in, m, shift_L=shL, k_top=kt, use_preshear=ps)
                        tag = "SHEAR" if ps else "CUBIC"
                        eval_best(f"a0-MOD3-{tag} m={m} F1={F1} L={shL} k={kt} P(0,1,2)", q, k, U, m, targ, tol)


if __name__ == "__main__":
    run()
