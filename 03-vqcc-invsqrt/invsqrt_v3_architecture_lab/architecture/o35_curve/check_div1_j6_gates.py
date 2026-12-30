# SPDX-License-Identifier: Apache-2.0
"""Check exact Kickmix gate-level circuit & cost of DIV1 rounding tweaks (j6_1, j6_2s, j6_1_j17)
vs council58/short_div1.py (381.0 T), and verify zero wraps over all 3,133,452 inputs!
"""
import os, sys, json, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

import core
from stream import splice
import explore_short as E
import full_domain_verify as FD
import test_tapered_a0 as A0
from screen_v3_comprehensive import div1_param

def analyze_j5_j6_j7_bits():
    """Exhaustively analyze the exact bits r[-5..-2] and carries at j=6,7,8 as Boolean functions
    of (s5, s6, s7, b_words) for j6_mode in ('s', '1', '2s')."""
    # Exact U evolution at j=5, 6, 7 in units of 2^-5:
    # Before j=5: U is a multiple of 2^0 = 32 (since j=1..4 have sq_pos = 4, 2, 0, -2 -> wait: j=4 has sq_pos=-2, pos=1?!
    # Let's check exact U mod 32 after j=4, 5, 6, 7 by running div1_param on 10,000 real inputs!
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    sn0 = specs[0]["small_n"]
    xs = np.arange(4, 20004, dtype=np.int64)
    k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=sn0)

    for j6_mode in ("s", "1", "2s"):
        m = 6; F1 = 5; rows = 18
        U = dr.astype(np.int64) << F1
        s = {1: (U < 0).astype(np.int64)}
        B_acc = q.astype(np.int64).copy()
        print(f"\n=== Exact low-bit trace for j6_mode = '{j6_mode}' ===")
        for j in range(1, 9):
            sj = s[j]; bj = 1 - sj
            sq_pos = 6 - 2 * j
            sh_lin = 9 - 2 * j + F1
            if sq_pos >= -F1:
                T_val = (B_acc << sh_lin) + (bj << (sq_pos + 2 + F1)) + ((1 + 2 * sj) << (sq_pos + F1))
                cin = 0
            else:
                B_full = (B_acc << 1) | bj
                rsh = -(sq_pos + 2 + F1)
                if rsh < 0:
                    T_val = B_full << 1
                    cin = sj if j6_mode == "s" else (1 if j6_mode == "1" else 2 * sj)
                elif rsh == 1:
                    T_val = B_full >> 1
                    cin = sj
                else:
                    T_val = B_full >> rsh
                    d_m1 = (B_full >> (rsh - 1)) & 1
                    d_m2 = (B_full >> (rsh - 2)) & 1
                    cin = np.where(sj == s[7], d_m2, d_m1)
            # Check what carry enters bit pos = -2 (units of 8) at j=6, bit pos = -4 (units of 2) at j=7, and bit -5 at j=8!
            if j == 6:
                # U before j=6 (from j=5) mod 8:
                u_mod8 = U & 7
                # In frame sj: U_framed = U ^ (-1 if sj==0 else 0)... wait:
                # Let's check exact U_next vs frame addition at pos=-2 (shift 3):
                # U_next = U - (1 - 2*sj)*(T_val + cin).
                # Look at (U_next >> 3) vs (U >> 3) - (1 - 2*sj)*((T_val >> 3) + c_in_m2):
                # For sj=0: (U - (T_val + cin)) >> 3 = (U >> 3) - (T_val >> 3) - ((T_val&7) + cin > (U&7))
                # For sj=1: (U + (T_val + cin)) >> 3 = (U >> 3) + (T_val >> 3) + (((U&7) + (T_val&7) + cin) >> 3)
                # Let's compute required c_in_m2 in {0, 1} for frame-based subtraction:
                # Frame-based step in short_div1.py:
                #   U_framed = U ^ (~0 if sj==0? No: xor(tgt, ONE, a) complements when a=0! So ~U when sj=0, U when sj=1!)
                #   Wait: ~U + (T + cin) = -1 - U + T + cin -> complement -> U - T - cin! (Exact!)
                #   When sj=1: U + (T + cin) -> exact!
                # Check exact low 3 bits of U before j=6 and T_val+cin:
                u_lo = U & 7
                t_lo = (T_val + cin) & 7
                # Wait: in short_div1.py, at j=6, r[-2] (bit 3 = weight 8) is allocated!
                # Check exact carry into bit 3 (weight 8):
                # If sj=0: U_next = U - (T + cin); floor((U - T - cin)/8) = (U>>3) - (T>>3) - (1 if (u_lo - t_lo) < 0 else 0)
                # If sj=1: U_next = U + (T + cin); floor((U + T + cin)/8) = (U>>3) + (T>>3) + (1 if (u_lo + t_lo) >= 8 else 0)
                c_eff = np.where(sj == 0, ((u_lo - t_lo) < 0).astype(np.int64), ((u_lo + t_lo) >= 8).astype(np.int64))
                # Express c_eff as a truth table of (s5, s6)!
                tt = {}
                for a5 in (0, 1):
                    for a6 in (0, 1):
                        mask = (s[5] == a5) & (s[6] == a6)
                        if mask.any():
                            vals = np.unique(c_eff[mask]).tolist()
                            tt[(a5, a6)] = vals
                print(f"  j=6 carry into pos=-2 (weight 8) by (s5, s6): {tt}")
                # Check U_next mod 8 by (s5, s6):
                u_next_full = U - (1 - 2 * sj) * (T_val + cin)
                tt_rem = {}
                for a5 in (0, 1):
                    for a6 in (0, 1):
                        mask = (s[5] == a5) & (s[6] == a6)
                        if mask.any():
                            tt_rem[(a5, a6)] = np.unique(u_next_full[mask] & 7).tolist()
                print(f"  j=6 U_next mod 8 by (s5, s6): {tt_rem}")

            if j == 7:
                # At j=7, pos=-4 (weight 2). Check U & 1 (bit -5), U & 7 (bits -5,-4,-3), and carry into pos=-4 (weight 2)!
                u_lo = U & 1
                t_lo = (T_val + cin) & 1
                # Wait: T_val = B_full >> 1, which starts at pos=-5 (weight 1)!
                # So carry from bit -5 (weight 1) into bit -4 (weight 2):
                # sj=0: (u_lo - t_lo) < 0  (Wait: T_val + cin could have bit 0 = (T_val&1) ^ (cin&1) + carry! Use full mod 2!)
                # Let's check exact U_next >> 1 vs (U >> 1) - (1-2*sj)*((T_val >> 1) + c_eff):
                u_next_full = U - (1 - 2 * sj) * (T_val + cin)
                diff = np.where(sj == 0, (U >> 1) - (T_val >> 1) - (u_next_full >> 1), (u_next_full >> 1) - (U >> 1) - (T_val >> 1))
                tt = {}
                for a5 in (0, 1):
                    for a6 in (0, 1):
                        for a7 in (0, 1):
                            mask = (s[5] == a5) & (s[6] == a6) & (s[7] == a7)
                            if mask.any():
                                tt[(a5, a6, a7)] = np.unique(diff[mask]).tolist()
                print(f"  j=7 carry into pos=-4 (weight 2) by (s5, s6, s7): {tt}")
                # Check U_next & 1 (bit -5!) by (s5, s6, s7):
                tt_b5 = {}
                for a5 in (0, 1):
                    for a6 in (0, 1):
                        for a7 in (0, 1):
                            mask = (s[5] == a5) & (s[6] == a6) & (s[7] == a7)
                            if mask.any():
                                tt_b5[(a5, a6, a7)] = np.unique(u_next_full[mask] & 1).tolist()
                print(f"  j=7 U_next bit -5 by (s5, s6, s7): {tt_b5}")
                # Check U_next >> 1 mod 4 (bits -4, -3) BEFORE j=7!
                tt_pre = {}
                for a5 in (0, 1):
                    for a6 in (0, 1):
                        mask = (s[5] == a5) & (s[6] == a6)
                        if mask.any():
                            tt_pre[(a5, a6)] = np.unique((U[mask] >> 1) & 3).tolist()
                print(f"  pre-j=7 bits (-4,-3) by (s5, s6): {tt_pre}")

            U_next = U - (1 - 2 * sj) * (T_val + cin)
            w_bits = (22 - m - j) + F1
            U = E._wrap(U_next, w_bits)
            s[j + 1] = (U < 0).astype(np.int64)
            B_acc = (B_acc << 1) | bj

def verify_full_domain_wraps():
    """Verify w1 == 0 and w2 == 0 across ALL 3,133,452 legal inputs for j6_1 and j6_1_j17!"""
    specs = json.loads((SHORT / "a1_champions_3133452.json").read_text())
    sn0 = specs[0]["small_n"]
    N = 3133452
    for nm, j6, j7, tm in [("j6_1", "1", "s", "adapt"), ("j6_1_j17", "1", "s", "adapt_j17"), ("j6_2s", "2s", "s", "adapt")]:
        t0 = time.perf_counter()
        w1_tot = w2_tot = 0
        dmin = 1e9; dmax = -1e9
        pmin = 1 << 30; pmax = -(1 << 30)
        for s0 in range(0, N, 262144):
            e0 = min(N, s0 + 262144)
            xs = np.arange(s0 + 1, e0 + 1, dtype=np.int64)
            k, n, q, dr = FD.norm_root_full_m(xs, 6, small_n=sn0)
            s1, _, w1 = div1_param(q, dr, j6, j7, tm)
            D = E.div2_dividend_m(s1, 18)
            z2, _, w2 = A0.tapered_odd_div(q, D, 6, K=11, rows=19, F=1)
            w1_tot += w1; w2_tot += w2
            P = -(z2[1] << 19)
            for jj in range(2, 21): P += (1 - z2[jj]) << (20 - jj)
            P ^= np.where(k <= 7, 0, k - 7)
            pmin = min(pmin, int(P.min())); pmax = max(pmax, int(P.max()))
            m4 = xs >= 4
            if m4.any():
                c = (2 * q[m4] + 1) * 8.0
                t_ex = (c - np.sqrt(n[m4].astype(np.float64))) / c
                dp2 = 2.0 * (P[m4] - (1 << 26) * t_ex)
                dmin = min(dmin, float(dp2.min())); dmax = max(dmax, float(dp2.max()))
        print(f"FULL 3,133,452 [{nm:10s}]: w1={w1_tot} w2={w2_tot} P=[{pmin},{pmax}] 2(P-Pex)=[{dmin:+.3f},{dmax:+.3f}] span={dmax-dmin:.3f} ({time.perf_counter()-t0:.1f}s)", flush=True)

if __name__ == "__main__":
    analyze_j5_j6_j7_bits()
    verify_full_domain_wraps()
