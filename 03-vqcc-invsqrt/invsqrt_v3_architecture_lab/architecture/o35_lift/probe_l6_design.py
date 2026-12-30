# SPDX-License-Identifier: Apache-2.0
"""Inspect exact column layouts and algebraic identities for L=6 (6+2) on BOTH p0.npy and j61_L6_h6_4q2and_Hge0_cap60:
  1. BOTH-SIDES A7 (9 compressor ANDs, NO s!) exact columns & c_into_512 range & hi_A7 - offset identity!
  2. Reverse X_rec (A8_new, 17 compressor ANDs) exact hi_A8 - 11 decomposition!
  3. Check q4 == a5 & a4 & ~q3 AND q4 & c6 == 0 (for BOTH T_old and T_new, BOTH L=6 tables)!
  4. Check L=6 A5 (q>>3) structure for possible cheap HMR erase in R7!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
CURVE = ROOT / "o35_curve"
SHORT = ROOT / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))
sys.path.insert(0, str(CURVE))

from short_audit import formula
from verify_full_domain_taps import load_front_db


def main():
    _, sq, c3 = formula(0)
    H_p0 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    p_p0 = np.unique(np.load(COUNCIL / "p0.npy", mmap_mode="r")["p"].astype(np.int64))
    H_j61 = np.load(CURVE / "H_j61_L6_h6_4q2and_Hge0_cap60.npy")
    p_j61 = np.unique(load_front_db("j6_1")["p"].astype(np.int64))

    for nm, H6, p6 in [("council58 p0.npy", H_p0, p_p0), ("j61_L6_h6_4q2and_Hge0_cap60", H_j61, p_j61)]:
        T = p6 >> 6; L = p6 & 63
        h = H6[T + 8192]; q = (L + h) >> 6; L_out = (L + h) & 63; T_new = T + q
        s = (T < 0).astype(np.int64)
        M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
        c0 = q & 1; c1 = (q >> 1) & 1; qhi = q >> 2

        print(f"\n=== L=6 [{nm}] (N={len(p6):,}) ===")
        # 1. Verify BOTH-SIDES A7 (m64=3, m32=7, c0=-224, const=-2752, rem512=320)
        #    Remember: -2752 = -6*512 + 320! (320 = 256 + 64 -> col 8 has const 1, col 6 has const 1!)
        for side, Mc in [("T_old", M), ("T_new", Mn)]:
            A7 = Mc >> 6
            b = [(A7 >> i) & 1 for i in range(7)]
            col5 = (1-(b[0]^b[6])) + (1-(b[1]^b[5])) + (1-(b[2]^b[4]))                  # 3 bits
            col6 = b[0] + (1-(b[1]^b[6])) + (1-(b[2]^b[5])) + 1                         # 3 bits + const 1!
            col7 = b[1] + (1-(b[2]^b[6])) + (1-(b[3]^b[5])) + (1-c0)                    # 4 bits
            col8 = b[2] + (1-(b[3]^b[6])) + (1-(b[4]^b[5])) + (1-c1) + 1                # 4 bits + const 1!
            S_lo = (col5 << 5) + (col6 << 6) + (col7 << 7) + (col8 << 8)
            c512 = S_lo >> 9
            hi_A7 = (A7 >> 3) + (1-(b[4]^b[6])) + 2*(1-(b[5]^b[6]))
            qhi_pred = hi_A7 + c512 - 6
            err = int(np.sum(qhi_pred != qhi))
            print(f"  BOTH-SIDES A7 ({side}): err={err}, c512 in [{c512.min()}, {c512.max()}], hi_A7 in [{hi_A7.min()}, {hi_A7.max()}]")

        # 2. Verify q4 = (qhi >> 4) == a5 & a4 & ~qhi[3] AND q4 & c6 == 0!
        a4 = (M >> 11) & 1; a5 = (M >> 12) & 1
        a4n = (Mn >> 11) & 1; a5n = (Mn >> 12) & 1
        q4 = (qhi >> 4) & 1; q3 = (qhi >> 3) & 1
        # Carry into bit 6 (c6) when adding q to T_old:
        c6 = ((T & 63) + (q & 63)) >> 6
        # Carry into bit 7 (c7) when adding q to T_old:
        c7 = ((T & 127) + q) >> 7
        print(f"  q4==a5&a4&~q3 (old/new): err={int(np.sum(q4 != (a5&a4&(1-q3))))} / {int(np.sum(q4 != (a5n&a4n&(1-q3))))}")
        print(f"  q4 & c6 == 0? max={int((q4 & c6).max())}, q4==1 count={int(q4.sum())}")
        # Also check C_hi = qhi + k2!
        k2 = ((T & 3) + (q & 3)) >> 2
        Chi = qhi + k2
        c6_chi = (((T >> 2) & 15) + (Chi & 15)) >> 4
        print(f"  C_hi max={Chi.max()}, Chi[4]==a5&a4&~Chi[3] err(old/new)={int(np.sum((Chi>>4) != (a5&a4&(1-((Chi>>3)&1)))))} / {int(np.sum((Chi>>4) != (a5n&a4n&(1-((Chi>>3)&1)))))}, Chi[4]&c6==0? {int(((Chi>>4)&c6_chi).max())}")

        # 3. Verify hi_A7 - 6 mod 16 algebraic decomposition (EXACT same 4 vars b3, b4, b5, b6 as L=7 hi_A7 - 6!!)!
        #    WAIT A SECOND!! LOOK AT hi_A7 FOR L=6!!
        #    hi_A7 = (A7 >> 3) + (1-(b4^b6)) + 2*(1-(b5^b6))  -> IDENTICAL FORMULA TO L=7 hi_A7 - 6!!
        #    Check: (b3 + (1-(b4^b6))) + 2*(b4 + (1-(b5^b6))) + 4*b5 + 8*b6 - 6 (mod 16)!
        #    Col 0: b3 + ~(b4^b6) -> sum = b3^b4^b6^1, carry = b3 & ~(b4^b6)!
        #    Wait: simplify hi_A7 - 6 mod 16 = (b3, b4, b5, b6) + (~(b4^b6), ~(b5^b6), 0, 0) + 10 (mod 16)!
        #    Remember 10 = 0b1010 = 2 + 8!
        #    At col 1: b4 + ~(b5^b6) + 1!
        #    Check col 1+2: b5 + 1? Let's verify exact 2-term sum for hi_A7 - 6 mod 16!
        av4 = np.arange(16)
        b3, b4, b5, b6 = [(av4 >> i) & 1 for i in range(4)]
        hi7_m6 = (av4 + (1 - (b4 ^ b6)) + 2 * (1 - (b5 ^ b6)) - 6) & 15
        # Notice: (b4 + 2*b5 + 4*b6) + (1-(b5^b6)) - 3 (shifted by 1 bit) IS LITERALLY L=7's (hi_A5 - 3) mod 8!!
        # CHECK!! hi7_m6 = (b3 + (1-(b4^b6))) + 2*((b4 + 2*b5 + 4*b6 + (1-(b5^b6)) - 3) mod 8)  (mod 16)!!
        # AND we ALREADY PROVED: (b4 + 2*b5 + 4*b6 + (1-(b5^b6)) - 3) mod 8 == (b4 + (b5^b6)) + 2*(~b6) + 4*(~b6 ^ (b5&b6))!!
        lhs = ((b3 + (1 - (b4 ^ b6))) + 2 * ((b4 + (b5 ^ b6)) + 2 * (1 - b6) + 4 * ((1 - b6) ^ (b5 & b6)))) & 15
        assert np.array_equal(hi7_m6, lhs), "hi7_m6 identity failed!"
        print("  VERIFIED: L=6 (hi_A7 - 6) mod 16 == (b3 + ~(b4^b6)) + 2*(b4 + (b5^b6) + 2*(~b6) + 4*(~b6 ^ (b5&b6))) (EXACT!)")

        # 4. Verify L=6 Reverse X_rec (A8_new): hi_A8 - 11 mod 32!
        #    X_rec: A8 = Mn >> 5, b0..b7.
        #    hi_A8 = (A8 >> 3) + (1-(b4^b7)) + (1-(b5^b6)) + 2*(1-(b5^b7)) + 4*(1-(b6^b7))
        #    Note: hi_A8 - 11 = (b3 + ~(b4^b7) + ~(b5^b6)) + 2*((b4 + 2*b5 + 4*b6 + 8*b7 + ~(b5^b7) + 2*(~(b6^b7)) - 6) mod 16) + 1?
        #    Check: -11 = -12 + 1 = 2*(-6) + 1!
        av5 = np.arange(32)
        c3b, c4b, c5b, c6b, c7b = [(av5 >> i) & 1 for i in range(5)]
        hi8_m11 = (av5 + (1-(c4b^c7b)) + (1-(c5b^c6b)) + 2*(1-(c5b^c7b)) + 4*(1-(c6b^c7b)) - 11) & 31
        # Check: (c4b, c5b, c6b, c7b) + ~(c5b^c7b) + 2*~(c6b^c7b) - 6 IS LITERALLY hi7_m6 ON (c4b, c5b, c6b, c7b)!!
        hi8_chk = ((c3b + (1-(c4b^c7b)) + (1-(c5b^c6b)) + 1) + 2 * (
            (c4b + (1-(c5b^c7b))) + 2 * ((c5b + (c6b^c7b)) + 2*(1-c7b) + 4*((1-c7b)^(c6b&c7b)))
        )) & 31
        assert np.array_equal(hi8_m11, hi8_chk), "hi8_m11 identity failed!"
        print("  VERIFIED: L=6 (hi_A8 - 11) mod 32 RECURSIVE DECOMPOSITION EXACT!!")

if __name__ == "__main__":
    main()
