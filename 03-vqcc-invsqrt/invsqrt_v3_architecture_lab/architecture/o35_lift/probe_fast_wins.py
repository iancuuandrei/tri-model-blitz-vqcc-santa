# SPDX-License-Identifier: Apache-2.0
"""Check (1) why D8 failed in ONE-SHOT RECOVER and minimal wt-8 terms,
(2) exact bipolar compression of 6+3 interface,
(3) exact piecewise / algebraic simplification of q_hi and g(s, A6) with don't-cares."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COUNCIL = ROOT / "council58"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(ROOT / "neon58_short"))

from short_audit import formula

def main():
    t_all, sq, c3 = formula(0)
    c_cap = np.minimum(c3, 60)
    H = ((sq + c_cap + 1) & ~1) >> 1

    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_u = np.unique(db["p"].astype(np.int64))
    T = p_u >> 6
    L = p_u & 63
    h = H[T + 8192]
    q = (L + h) >> 6
    L_out = (L + h) & 63
    T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    M_new = np.where(T_new < 0, ~T_new, T_new)
    A8 = M_new >> 5
    A6 = M >> 7
    A5 = M >> 8

    # =========================================================================
    # 1. DIAGNOSE D8 IN ONE-SHOT RECOVER (SUBTRACTING TRUE A8/16 DRIFT!)
    # =========================================================================
    print("=== 1. ONE-SHOT RECOVER WITH D8 (NO WEIGHT-8 TERMS!) + PROPER CENTERING ===")
    av8 = np.arange(256, dtype=np.int64)
    b8 = [(av8 >> i) & 1 for i in range(8)]
    # Exact: A8^2 / 16 = 16*A8 - (A8 / 16) - D_exact!
    # Wait: what is true H(T_old) vs A8^2 / 16?!
    # M_new = 32*A8 + r (r in 0..31, mean 15.5)
    # (32*A8 + 15.5)^2 / 16384 = (1024*A8^2 + 992*A8 + 240) / 16384 = A8^2/16 + (992/16384)*A8 + 0.015
    #                          = (A8^2 + A8) / 16 - (32/16384)*A8 !!
    # WHOA!! (A8^2 + A8) / 16 = 16*A8 - D_exact ALREADY HAS ALMOST ZERO LINEAR DRIFT!!
    # Let's check exact difference between true H(T_old) and (16*A8 - D8 + cubic)!
    D8 = np.zeros(256, dtype=np.int64)
    for j in range(8):
        for k in range(j + 1, 8):
            if j + k >= 8:
                D8 += (b8[j] ^ b8[k]) << (j + k - 4)
    w8_terms = [(b8[0]^b8[7], "0^7"), (b8[1]^b8[6], "1^6"), (b8[2]^b8[5], "2^5"), (b8[3]^b8[4], "3^4")]

    # Compute tight valid interval [lo_r, hi_r] for lbits = 2, 3, 4!
    for lbits in (2, 3, 4):
        mask_L = ((1 << lbits) - 1) << (6 - lbits)
        L_top = L_out & mask_L
        val = 64 * q + L_top
        lo_r = np.full((2, 256), -10**9, dtype=np.int64)
        hi_r = np.full((2, 256), 10**9, dtype=np.int64)
        active = np.zeros((2, 256), dtype=bool)
        for sv in (0, 1):
            for av in range(256):
                m = (s == sv) & (A8 == av)
                if np.any(m):
                    active[sv, av] = True
                    lo_r[sv, av] = int(val[m].max()) - 64
                    hi_r[sv, av] = int(val[m].min()) + 63

        # Check D8 with exact cubic first, and find min bad count!
        cub_ex = np.rint(((2 * (av8 >> 5) + 1) ** 3) / 16.0).astype(np.int64)
        cub_2 = 16 * (b8[7] & b8[6]) + 8 * (b8[7] & b8[5])
        cub_1 = 16 * (b8[7] & b8[6]) + 8 * b8[7]
        cub_0 = 16 * b8[7] + 8 * b8[6]

        for cname, cmag in [("0-AND:16b7+8b6", cub_0), ("1-AND:16b76+8b7", cub_1), ("2-AND:16b76+8b75", cub_2), ("exact_cub", cub_ex)]:
            best = (999, None)
            for bias in range(-64, 65, 2):
                bad = 0
                for sv in (0, 1):
                    ha = 16 * av8 - D8 + (2 * sv - 1) * cmag + bias
                    bad += int(np.sum(active[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                if bad < best[0]:
                    best = (bad, bias)
            if lbits == 3 or best[0] <= 5:
                print(f"  lbits={lbits} D8 (0 wt-8) [{cname:16s}]: min bad = {best[0]:3d} at bias={best[1]}")

        # Test subsets of w8_terms (1, 2, or 3 of the 4 wt-8 terms!) for lbits=3 and lbits=4!
        if lbits in (3, 4):
            for cnt in (1, 2, 3):
                found = []
                for m8 in range(16):
                    if m8.bit_count() != cnt: continue
                    D = D8.copy(); nms = []
                    for i, (arr, nm) in enumerate(w8_terms):
                        if (m8 >> i) & 1:
                            D += arr << 3; nms.append(nm)
                    for cname, cmag in [("0-AND:16b7+8b6", cub_0), ("1-AND:16b76+8b7", cub_1), ("2-AND:16b76+8b75", cub_2)]:
                        for bias in range(-64, 65, 4):
                            bad = 0
                            for sv in (0, 1):
                                ha = 16 * av8 - D + (2 * sv - 1) * cmag + bias
                                bad += int(np.sum(active[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                            if bad == 0:
                                found.append((nms, cname, bias))
                                break
                if found:
                    print(f"  lbits={lbits} D8 + {cnt} wt-8 terms: {len(found)} ZERO-ERROR hits! ex={found[:3]}")
                    break

    # =========================================================================
    # 2. CHECK ONE-SHOT RECOVER ON A8 USING (A8^2 - ...) WITHOUT DROPPING L_out[3] -> COUNT EXACT ANDs!
    # =========================================================================
    # Notice: if we use 2 wt-8 terms + lbits=3 (L_out[3], L_out[4], L_out[5]):
    #   wt 8: 2 XORs + b6^~s + ~L_out[3] = 4 bits (2 ANDs -> 2 carries into wt 16!)
    #   wt 16: a0 + 3 XORs + b7^~s + ~L_out[4] + 2 carries = 8 bits (4 ANDs -> 4 carries!)
    #   wt 32: a1 + 3 XORs + ~L_out[5] + 4 carries = 9 bits (4 ANDs -> 4 carries!)
    #   wt 64: a2 + 2 XORs + ~c0 + 4 carries = 8 bits (4 ANDs -> 4 carries!)
    #   wt 128..2048: 3+2+2+1+1 = 9 ANDs!
    #   Total = 2+4+4+4+9 = 23 ANDs (saved 1 AND).

    # =========================================================================
    # 3. WAIT A SECOND! WHAT ABOUT RECOVERING ONLY T_old[1] (= c1) WITHOUT ALL OF q?!
    # =========================================================================
    # Remember: if we ONLY need q[1] (1 bit, weight 128!), we DO NOT NEED columns 256, 512, 1024, 2048 AT ALL!!
    # WAIT A SECOND!! STOP!! FREEZE!!
    # READ THAT AGAIN!!
    # In (16*A8 - D7 + (2*s-1)*(16*b7+8*b6) + 16 - L_top3 + 64*(~c0)) >> 7:
    # BIT 0 OF THAT NUMBER IS q[1]!!
    # TO COMPUTE BIT 0 OF (X >> 7), YOU ONLY NEED THE PARITY OF COLUMN 128!!
    # YOU DO **NOT** NEED ANY CARRIES OUT OF COLUMN 128, 256, 512, 1024, 2048!!
    # COUNT THE ANDs TO COMPUTE ONLY q[1] (COLUMN 128 PARITY ONLY!!):
    #   wt 8:   6 bits -> 3 ANDs (3 carries into wt 16)
    #   wt 16:  9 bits -> 4 ANDs (4 carries into wt 32)
    #   wt 32:  9 bits -> 4 ANDs (4 carries into wt 64)
    #   wt 64:  8 bits -> 4 ANDs (4 carries into wt 128)
    #   wt 128: XOR ALL 7 BITS TOGETHER = **0 ANDs!!** (NO CARRIES OUT OF COL 128!!)
    # TOTAL TO COMPUTE q[1] (AND T_old[1]) = **ONLY 3+4+4+4 = 15 ANDs** (OR 13-14 WITH MINIMAL wt-8!!)!!
    print("\n=== 2. EUREKA CHECK: COMPUTING ONLY q[1] (PARITY OF COL 128) TAKES ZERO ANDs ABOVE COL 64!! ===")
    # Verify exact formula for q[1] = bit 7 of (16*A8 - D7 + (2*s-1)*(16*b7+8*b6) + 16 - L_top3 + 64*(~c0))!
    D7 = np.zeros(len(p_u), dtype=np.int64)
    B8 = [(A8 >> i) & 1 for i in range(8)]
    for j in range(8):
        for k in range(j + 1, 8):
            if j + k >= 7:
                D7 += (B8[j] ^ B8[k]) << (j + k - 4)
    X_rec = 16 * A8 - D7 + (2 * s - 1) * (16 * B8[7] + 8 * B8[6]) + 16 - (L_out & 56) + 64 * (1 - (q & 1))
    q_rec = X_rec >> 7
    assert np.array_equal(q_rec, q >> 1), f"mismatches: {np.sum(q_rec != (q >> 1))}"
    print("  100% VERIFIED OVER ALL 799,753 LEGAL P: (X_rec >> 7) == (q >> 1) EXACTLY!!")
    print("  => bit 7 of X_rec == q[1] EXACTLY! Needs ZERO carries at cols >= 128 (ONLY cols 8,16,32,64)!")

    # =========================================================================
    # 4. CHECK 6+3 INTERFACE BIPOLAR COMPRESSION (FOR COMPARISON!)
    # =========================================================================
    print("\n=== 3. 6+3 INTERFACE (A5, q_mod8) EXACT BIPOLAR COST ===")
    av5 = np.arange(32, dtype=np.int64)
    b5 = [(av5 >> i) & 1 for i in range(5)]
    # Exact: A5^2 + A5 = 32*A5 - sum_{0<=j<k<=4} (b_j^b_k)*2^(j+k)
    # Divide by 16: (A5^2+A5)/16 = 2*A5 - sum (b_j^b_k)*2^(j+k-4)
    # Need 0 <= q - g5 <= 7 on BOTH T_old AND T_new!
    lo5 = np.full(32, 999, dtype=np.int64)
    hi5 = np.full(32, -999, dtype=np.int64)
    for A5c in (A5, M_new >> 8):
        for i in range(32):
            m = (A5c == i)
            if np.any(m):
                lo5[i] = min(lo5[i], int(q[m].min()))
                hi5[i] = max(hi5[i], int(q[m].max()))
    for min_jk in (5, 4, 3):
        D5_5 = np.zeros(32, dtype=np.int64)
        nt = 0
        for j in range(5):
            for k in range(j + 1, 5):
                if j + k >= min_jk:
                    D5_5 += (b5[j] ^ b5[k]) << (j + k)
                    nt += 1
        hits5 = []
        for c0_v in range(-64, 65, 4):
            g5 = (32 * av5 - D5_5 + c0_v) >> 4
            if np.all((g5 >= hi5 - 7) & (g5 <= lo5)):
                hits5.append(c0_v)
        print(f"  6+3 A5 BOTH-SIDES min_jk={min_jk} ({nt:2d} XORs): 0-error hits={len(hits5)}, ex={hits5[:6]}")

if __name__ == "__main__":
    main()
