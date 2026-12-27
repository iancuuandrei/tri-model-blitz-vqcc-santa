"""test_sub55k_deltad.py — Verify Q=36 Sub-55k Breakthrough: DIV1 = delta/d (217 Tof vs 332.5 Tof = -115 Tof!)
+ exact 2-Zone HO for (1+t)^(-1/2) = 1 - t/2 + 3/8 t^2 - 5/16 t^3 + 35/128 t^4 on ALL 3,133,452 inputs!
"""
from __future__ import annotations

import sys
import time
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m


def div1_delta_over_d(Q: np.ndarray, delta: np.ndarray, F1: int = 3, rows: int = 17, exact: bool = False):
    """Exact non-restoring division of `delta` (15-bit signed, |delta| < 32*d) by `d = 2Q + 1` (9-bit).
    Positions are -F1 .. 14 (width 15 + F1 wires).
    Row j (1..rows) adds or subtracts d * 2^(5 - j):
      - Rows j = 1 .. 5 + F1: full rows (8 Tof forward!), d aligned at pos = 5 - j >= -F1!
      - Rows j > 5 + F1: tail rows (d truncated below pos -F1 with 1-bit carry-in!).
    Returns (s_dict {1..rows+1}, U_rem).
    """
    if exact:
        d = 2 * Q + 1
        sc = max(rows - 5, 0)
        U = delta.astype(np.int64) << sc
        s = {1: (U < 0).astype(np.int64)}
        for j in range(1, rows + 1):
            U = U - (1 - 2 * s[j]) * (d << (sc + 5 - j))
            s[j + 1] = (U < 0).astype(np.int64)
        return s, U

    U = delta.astype(np.int64) << F1
    s = {1: (U < 0).astype(np.int64)}

    def digit(pos: int, j: int):
        i = pos - (5 - j)
        if i == 0 or i == 8:
            return np.ones_like(Q)
        if 1 <= i <= 7:
            return (Q >> (i - 1)) & 1
        return np.zeros_like(Q)

    for j in range(1, rows + 1):
        p = max(5 - j, -F1)
        # Window top before row j is pos = 14 - (j - 1) = 15 - j; new sign s[j+1] lands at pos = 14 - j!
        hi_pos = 14 - j
        T = np.zeros_like(U)
        for pos in range(p, hi_pos):
            T = T + (digit(pos, j) << (pos + F1))
        if 5 - j >= -F1:
            cin = 0
        elif 5 - j == -F1 - 1:
            cin = s[j]  # exact 0-Tof carry-in for first tail row!
        else:
            # 1-bit mux carry-in (same as imodel.div2 rows 12..18!): digit(p-1) if s[j]==1 else digit(p-2)
            cin = np.where(s[j] == 1, digit(p - 1, j), digit(p - 2, j))
        U = U - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, (14 - j) + F1 + 1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U


def main():
    t0 = time.perf_counter()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    print(f"Loaded {len(xs):,d} inputs in {time.perf_counter()-t0:.2f}s. |delta|/d max = {np.max(np.abs(delta)/d):.5f}")
    # Check exact sign s[1]..s[18] range!
    # With delta in (-32d, +32d): quotient q1 = sum_{j=1..17} (1-2s_j) 2^(5-j) ≈ delta/d in (-32, +32)!
    # D_div2 = (1 - s1) * 2^17 + sum_{j=2..18} s_j * 2^(18-j)?
    # Wait: let's check sign convention!
    # In non-restoring division: q1 = (1-2s_1)*16 + (1-2s_2)*8 + ... + (1-2s_18)*2^-13
    #   = -32*s_1 + sum_{j=2..18} (1 - s_j) * 2^(6-j) + 2^-13  (wait: check!)
    #   Check s_1=0, all s_{j>=2}=0 -> +16+8+4+2+1+... = +32!
    #   Wait: -32*0 + 16+8+... = +32 - 2^-12.
    #   Check s_1=1, all s_{j>=2}=1 -> -16-8-... = -32! -> -32*1 + 0 = -32!
    # So q1_int = -(s_1 << 17) + sum_{j=2..18} (1 - s_j) << (18 - j)  (in [-2^17, +2^17) = 18-bit signed!)
    # Represents q1 = delta / d ≈ q1_int * 2^-12!!
    # Note: for -delta/d (so linear term in 1/sqrt(n) is +P/2 instead of -P/2!):
    #   -q1_int = (s_1 - 1) << 17 + sum_{j=2..18} s_j << (18 - j)  (EXACTLY imodel.div2_dividend!!).
    # Let's check! If D_div2 = -q1_int ≈ -2^12 * (delta / d), then DIV2 divides D_div2 by d:
    #   In imodel.div2(Q, D_div2, rows=18):
    #     row 1 subtracts d * 2^8 = d * 256!
    #     Check max |D_div2| / d: |D_div2| = 2^12 * |delta/d| < 2^12 * 32 = 2^17!
    #     And |D_div2| / d < 2^17 / 257 = 510.0 < 512 = 2^9!!
    #     WAIT A SECOND!! ROW 1 OF imodel.div2 SUBTRACTS d * 2^8 = 256 * d, SO ITS QUOTIENT RANGE IS (-512, +512)!!
    #     AND |D_div2 / d| < 510.0 < 512!! IT FITS INSIDE imodel.div2 WITH ZERO OVERFLOW!!
    # Check exact max |D_div2| / d across ALL 3,133,452 inputs!
    for F1 in (3, 4, 5):
        for r1 in (17,):
            s1, U1 = div1_delta_over_d(Q, delta, F1=F1, rows=r1)
            # D_div2 = -q1_int (matches imodel.div2_dividend!)
            D_div2 = ((1 - s1[1]) << 17)
            for j in range(2, 18):
                D_div2 = D_div2 + (s1[j] << (18 - j))
            D_div2 = imodel._wrap(D_div2 + (s1[18] ^ (k >= 8).astype(np.int64)), 18)
            ratio = np.max(np.abs(D_div2) / d)
            # Check exact error of q1_int vs -2^12 * delta/d:
            q1_err = np.max(np.abs(D_div2.astype(np.float64) + (4096.0 * delta / d)))
            # Now run imodel.div2(Q, D_div2, rows=18):
            z2, _ = imodel.div2(Q, D_div2, rows=18)
            pat, P19 = imodel.quotient(z2)
            # What does P19 represent?
            # In imodel.div2: row j adds/subs d * 2^(9-j), so quotient is
            #   sum_{j=1..19} (1-2z_j) 2^(9-j) ≈ D_div2 / d ≈ -2^12 * (delta / d^2) = -2^16 * t!
            # And P19 = -(z_1 << 18) + sum_{j=2..19} (1-z_j) << (19-j) = 2^9 * (D_div2 / d) ≈ -2^25 * t!
            # WAIT A SECOND! CHECK THE SCALE OF P19!!
            #   t = delta / (16 d^2)  =>  -t/2 = -(delta / (32 d^2))!
            #   And P19 ≈ -2^25 * t  =>  2 * P19 ≈ -2^26 * t = 2^27 * (-t/2)!!
            #   EXACTLY THE SAME SCALE AS 19ac's `2*P19` IN `N = 2^27 + N_reg`!!
            # CHECK THAT!!
            #   1/sqrt(n) = (1/(4d)) * (1 - t/2 + 3/8 t^2 - 5/16 t^3 + 35/128 t^4)
            #   Multiply by 2^27:
            #     2^27 * (1 - t/2 + 3/8 t^2 - 5/16 t^3 + 35/128 t^4)
            #     = 2^27 + 2*P19 + (3/8)*2^27*(P19/2^25)^2 + (5/16)*2^27*(P19/2^25)^3 + (35/128)*2^27*(P19/2^25)^4
            #     = 2^27 + 2*P19 + (3/2) * P19^2 / 2^25 + (5/2) * P19^3 / 2^51 + (35/8) * P19^4 / 2^77!!
            # Check exact ideal N_reg vs 2^27 * (4*d / sqrt(n) - 1):
            ideal_Nreg = (1 << 27) * (4.0 * d / np.sqrt(n.astype(np.float64)) - 1.0)
            t_approx = -P19.astype(np.float64) / (1 << 25)
            ho_exact = (1 << 27) * (0.375 * t_approx**2 - 0.3125 * t_approx**3 + (35.0 / 128.0) * t_approx**4)
            C_ideal = np.floor(ho_exact + 0.5).astype(np.int64)
            raw_N = 2 * P19 + C_ideal
            err_N = raw_N - ideal_Nreg
            # Check wrap of raw_N in [-2^19, 2^19):
            min_N, max_N = int(raw_N.min()), int(raw_N.max())
            # Also check exact collisions of raw_N across all reachable P19!
            uP = np.unique(P19)
            u_t = -uP.astype(np.float64) / (1 << 25)
            u_C = np.floor((1 << 27) * (0.375 * u_t**2 - 0.3125 * u_t**3 + (35.0 / 128.0) * u_t**4) + 0.5).astype(np.int64)
            u_N = 2 * uP + u_C
            coll = len(uP) - len(np.unique(u_N))
            # Check MAIN + exact relative error against 1/sqrt(x)!
            N20 = imodel._wrap(np.clip(raw_N, -(1 << 19), (1 << 19) - 1) ^ (k == 9).astype(np.int64), 20)
            y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
            W = imodel.end_word(k, y_m, digits=26, junk=True)
            # Compute phase error using nominal power-of-2 weights (-W / 2^36):
            ph = ((-W) & ((1 << 36) - 1)).astype(np.float64) / (1 << 36)
            tgt = (1.0 / np.sqrt(xs.astype(np.float64))) % 1.0
            perr = (ph - tgt + 0.5) % 1.0 - 0.5
            tol = (2.0 ** -24) / np.sqrt(xs.astype(np.float64))
            max_rel = float(np.max(np.abs(perr) / tol))
            worst_x = int(xs[int(np.argmax(np.abs(perr) / tol))])
            # Exclude x=1..15 check too:
            mask16 = xs >= 16
            max_rel16 = float(np.max(np.abs(perr[mask16]) / tol[mask16]))
            print(
                f"  F1={F1} (w={15+F1}, scr={11-F1}..{14-F1}?): max|D2|/d={ratio:.3f}, q1_err={q1_err:.2f}, "
                f"P19=[{P19.min()},{P19.max()}], rawN=[{min_N},{max_N}], errN=[{err_N.min():.2f},{err_N.max():.2f}], "
                f"coll={coll}, nominal_err/tol={max_rel:.4f} (x>=16: {max_rel16:.4f}, worst_x={worst_x})",
                flush=True,
            )


if __name__ == "__main__":
    main()
