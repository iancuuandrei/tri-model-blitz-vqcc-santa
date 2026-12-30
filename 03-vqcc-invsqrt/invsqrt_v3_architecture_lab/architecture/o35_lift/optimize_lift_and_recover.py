# SPDX-License-Identifier: Apache-2.0
"""Optimize algebraic formulas for BOTH LIFT (g / C_hi) and ONE-SHOT RECOVER (H_taylor - L_out),
and benchmark direct XOR-AND DAG synthesis vs bipolar column compression."""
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
    c0 = q & 1

    # =========================================================================
    # PART A: MINIMAL ONE-SHOT RECOVER FORMULA FROM (s, A8 = M_new>>5, L_out_top)
    # =========================================================================
    print("=== PART A: MINIMAL ONE-SHOT RECOVER FORMULA ===")
    # Remember: q == (h - L_out + 63) >> 6!
    # We want h_app(s, A8) such that for L_top = L_out & mask_L:
    #   q - ((h_app - L_top + bias) >> 6) in {0, 1} for ALL 799,753 legal P!
    # Equivalently, let Q_target = 64*q + L_top (so 64*q <= h_app + bias - L_top + 63? Wait:)
    #   q_est = floor((h_app - L_top + bias) / 64).
    #   We need q_est <= q <= q_est + 1
    #   <=> 64*(q - 1) <= h_app - L_top + bias <= 64*q + 63
    #   <=> 64*q + L_top - 64 <= h_app + bias <= 64*q + L_top + 63 !!
    # So for each (s, A8) bucket, the valid interval for (h_app + bias) is:
    #   lo_r[s, A8] = max(64*q + L_top) - 64
    #   hi_r[s, A8] = min(64*q + L_top) + 63 !!
    A8 = M_new >> 5  # 8 bits: 0..255!
    for lbits in (1, 2, 3, 4, 6):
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
        slack = (hi_r - lo_r)[active]
        print(f"  A8 + L_out top {lbits} bits: feasible={bool(slack.min()>=0)}, min_slack={slack.min():3d}, max_slack={slack.max():3d}")

    # Test truncated bipolar expansion of A8^2 / 16!!
    # Exact bipolar identity for 8-bit integer A8 in 0..255:
    #   A8^2 + A8 = 256*A8 - sum_{0<=j<k<=7} (b_j ^ b_k) * 2^(j+k)
    # Divide by 16 (>> 4):
    #   (A8^2 + A8) / 16 = 16*A8 - sum_{0<=j<k<=7} (b_j ^ b_k) * 2^(j+k-4) !!
    # Notice weights in units of H (where 64 = 1 unit of q!):
    #   j+k = 13: (6,7) -> wt 512 (= 8*64)
    #   j+k = 12: (5,7) -> wt 256 (= 4*64)
    #   j+k = 11: (4,7), (5,6) -> wt 128 (= 2*64)
    #   j+k = 10: (3,7), (4,6) -> wt 64  (= 1*64)
    #   j+k =  9: (2,7), (3,6), (4,5) -> wt 32 (= 1/2 * 64)
    #   j+k =  8: (1,7), (2,6), (3,5) -> wt 16 (= 1/4 * 64)
    #   j+k =  7: (0,7), (1,6), (2,5), (3,4) -> wt 8 (= 1/8 * 64)
    #   j+k =  6: (0,6), (1,5), (2,4) -> wt 4
    # AND cubic term is +(2*s - 1) * (A8/256)^3 * 31  (range [-31, +31]!!)!
    # WAIT A SECOND!
    # Look at (2*s - 1) * (A8/256)^3 * 31!
    # What if we approximate that cubic term with ONLY 1 OR 2 BITS?!
    # e.g., cub(s, b7, b6, b5):
    #   (b7 & b6) * 24? Wait: at A8=255 (b7=b6=b5=1), cub=31; at A8=192 (b7=1,b6=1,b5=0), cub=13; at A8=128 (b7=1,b6=0), cub=4!
    #   Check: 16*(b7&b6) + 8*(b7&b6&b5)? OR just 16*(b7&b6) + 8*(b7&b5) (linear combination of 2 products!)!
    #   Even simpler: 16*(b7&b6) + 8*(b7&b5) at:
    #     b7=0: 0 (true 0..4)
    #     100:  0 (true 4..7)
    #     101:  8 (true 7..13)
    #     110: 16 (true 13..20)
    #     111: 24 (true 20..31)
    #   Max error of 16*(b7&b6) + 8*(b7&b5) vs true cubic is ONLY 7 units (out of 64)!!
    #   Wait: EVEN SIMPLER — what about 16*b7*(b6+b5/2)? Let's test!
    print("\n  Testing truncated bipolar A8^2/16 + tiny cubic for ONE-SHOT RECOVER!")
    av8 = np.arange(256, dtype=np.int64)
    b8 = [(av8 >> i) & 1 for i in range(8)]
    for lbits in (1, 2, 3, 6):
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

        for min_jk in (9, 8, 7):
            D = np.zeros(256, dtype=np.int64)
            nterms = 0
            for j in range(8):
                for k in range(j + 1, 8):
                    if j + k >= min_jk:
                        D += (b8[j] ^ b8[k]) << (j + k - 4)
                        nterms += 1
            # Test cubic approximations:
            # 0: exact 3-bit cubic
            # 1: 16*(b7&b6) + 8*(b7&b5)  [2 ANDs? Wait with (2*s-1): that's (b7&b6^s) etc!]
            # 2: 24*(b7&b6) + 8*(b7&b5)  OR 16*(b7&b6)
            # 3: 16*b7 (ZERO ANDs for cubic magnitude!!)
            cub_cands = [
                ("0-AND: 16*b7", 16 * b8[7]),
                ("0-AND: 16*b7+8*b6", 16 * b8[7] + 8 * b8[6]),
                ("1-AND: 16*(b7&b6)", 16 * (b8[7] & b8[6])),
                ("1-AND: 16*(b7&b6)+8*b7", 16 * (b8[7] & b8[6]) + 8 * b8[7]),
                ("2-AND: 16*(b7&b6)+8*(b7&b5)", 16 * (b8[7] & b8[6]) + 8 * (b8[7] & b8[5])),
                ("3-bit exact", np.rint(((2 * (av8 >> 5) + 1) ** 3) / 16.0).astype(np.int64)),
            ]
            for cname, cmag in cub_cands:
                # Try bias in multiples of 8 (or 16!)
                hit = None
                for bias in range(-128, 129, 8):
                    bad = 0
                    for sv in (0, 1):
                        ha = 16 * av8 - D + (2 * sv - 1) * cmag + bias
                        bad += int(np.sum(active[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                    if bad == 0:
                        hit = bias
                        break
                if hit is not None:
                    print(f"    EXACT 0-ERROR! lbits={lbits} min_jk={min_jk} ({nterms:2d} XORs) cub=[{cname}] bias={hit}")
                    break  # show cheapest cubic for this (lbits, min_jk)

    # =========================================================================
    # PART B: EVEN SMALLER! CAN ONE-SHOT RECOVER WORK ON A7 = M_new>>6 (7 BITS!!)?
    # =========================================================================
    print("\n=== PART B: CAN ONE-SHOT RECOVER WORK ON A7 = M_new >> 6 (7 BITS ONLY!!)? ===")
    A7 = M_new >> 6  # 7 bits: 0..127!
    av7 = np.arange(128, dtype=np.int64)
    b7 = [(av7 >> i) & 1 for i in range(7)]
    for lbits in (3, 4, 5, 6):
        mask_L = ((1 << lbits) - 1) << (6 - lbits)
        L_top = L_out & mask_L
        val = 64 * q + L_top
        lo_r = np.full((2, 128), -10**9, dtype=np.int64)
        hi_r = np.full((2, 128), 10**9, dtype=np.int64)
        active = np.zeros((2, 128), dtype=bool)
        for sv in (0, 1):
            for av in range(128):
                m = (s == sv) & (A7 == av)
                if np.any(m):
                    active[sv, av] = True
                    lo_r[sv, av] = int(val[m].max()) - 64
                    hi_r[sv, av] = int(val[m].min()) + 63
        slack = (hi_r - lo_r)[active]
        print(f"  A7 + L_out top {lbits} bits: feasible={bool(slack.min()>=0)}, min_slack={slack.min():3d}, max_slack={slack.max():3d}")
        if slack.min() >= 0:
            # Test bipolar A7^2 / 4!
            # Exact: A7^2 + A7 = 128*A7 - sum_{0<=j<k<=6} (b_j^b_k)*2^(j+k)
            # Divide by 4 (>> 2): (A7^2 + A7)/4 = 32*A7 - sum (b_j^b_k)*2^(j+k-2)
            for min_jk in (7, 6, 5):
                D = np.zeros(128, dtype=np.int64)
                nterms = 0
                for j in range(7):
                    for k in range(j + 1, 7):
                        if j + k >= min_jk:
                            D += (b7[j] ^ b7[k]) << (j + k - 2)
                            nterms += 1
                for cname, cmag in [
                    ("0-AND: 16*b6+8*b5", 16 * b7[6] + 8 * b7[5]),
                    ("1-AND: 16*(b6&b5)", 16 * (b7[6] & b7[5])),
                    ("1-AND: 16*(b6&b5)+8*b6", 16 * (b7[6] & b7[5]) + 8 * b7[6]),
                    ("2-AND: 16*(b6&b5)+8*(b6&b4)", 16 * (b7[6] & b7[5]) + 8 * (b7[6] & b7[4])),
                    ("3-bit exact", np.rint(((2 * (av7 >> 4) + 1) ** 3) / 16.0).astype(np.int64)),
                ]:
                    best_b = (999, None)
                    for bias in range(-128, 129, 4):
                        bad = 0
                        for sv in (0, 1):
                            ha = 32 * av7 - D + (2 * sv - 1) * cmag + bias
                            bad += int(np.sum(active[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                        if bad < best_b[0]:
                            best_b = (bad, bias)
                    if best_b[0] <= 2:
                        print(f"    A7 lbits={lbits} min_jk={min_jk} ({nterms:2d} XORs) cub=[{cname}] bias={best_b[1]}: bad={best_b[0]}")
                        if best_b[0] == 0:
                            break

if __name__ == "__main__":
    main()
