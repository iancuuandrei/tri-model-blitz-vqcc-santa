# SPDX-License-Identifier: Apache-2.0
"""Find the absolute minimal-AND bipolar/algebraic column compressors for LIFT and ONE-SHOT RECOVER."""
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

def count_compressor_ands(col_counts, keep_lsb_from, max_col):
    """Exact minimum AND (FA/HA) count to compress column bit-counts `col_counts` (dict: power->count)
    discarding sum bits below `keep_lsb_from`, producing 1 final sum bit per column from `keep_lsb_from`..`max_col`.
    Note: Every FA (3->2) costs 1 AND; every HA (2->2) costs 1 AND.
    Wait: for columns BELOW keep_lsb_from, we do NOT need the sum bit; reducing `k` bits to `floor(k/2)` carries:
      - k=0,1: 0 carries, 0 ANDs
      - k=2: 1 carry (HA), 1 AND
      - k=3: 1 carry (maj), 1 AND
      - k=4: 2 carries (FA -> 1c+1s, HA(s,x4) -> 1c), 2 ANDs!
      - k=5: 2 carries (2 FAs -> 2c+1s), 2 ANDs!
      - k=6: 3 carries (2 FAs + 1 HA), 3 ANDs!
      - k=7: 3 carries (3 FAs), 3 ANDs!
      - k=8: 4 carries (3 FAs + 1 HA), 4 ANDs!
      - k=9: 4 carries (4 FAs), 4 ANDs!
    In general, reducing k bits to floor(k/2) carries (discarding LSB) takes EXACTLY floor(k/2) ANDs!
    AND for columns AT/ABOVE keep_lsb_from, reducing k bits to 1 sum bit + floor(k/2) carries ALSO takes
    EXACTLY floor(k/2) ANDs (since FA(3->1s+1c)=1 AND, HA(2->1s+1c)=1 AND)!
    WAIT A SECOND! CHECK THAT!
    - k=1: 0 ANDs, 0 carries
    - k=2: 1 HA = 1 AND, 1 carry
    - k=3: 1 FA = 1 AND, 1 carry
    - k=4: 1 FA (3->1s+1c) + 1 HA (2->1s+1c) = 2 ANDs, 2 carries!
    - k=5: 2 FAs (5->1s+2c) = 2 ANDs, 2 carries!
    - k=6: 2 FAs + 1 HA = 3 ANDs, 3 carries!
    - k=7: 3 FAs = 3 ANDs, 3 carries!
    - k=8: 3 FAs + 1 HA = 4 ANDs, 4 carries!
    - k=9: 4 FAs = 4 ANDs, 4 carries!
    EXACT FORMULA: at EVERY column j with total bits k_j (input + incoming carries),
      ANDs_j = k_j // 2,  carries_out_j = k_j // 2  (except if we know the max value is smaller, we can save 1 carry!).
    """
    tot_ands = 0
    carries = 0
    details = []
    min_col = min(col_counts.keys())
    for p in range(min_col, max_col + 1):
        k = col_counts.get(p, 0) + carries
        ands = k // 2
        # Wait: at max_col, if we only want sum bit (no carry out needed), 0 ANDs!
        if p == max_col:
            details.append((p, col_counts.get(p, 0), carries, k, 0))
            break
        tot_ands += ands
        details.append((p, col_counts.get(p, 0), carries, k, ands))
        carries = ands
    return tot_ands, details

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
    A6 = M >> 7
    A8 = M_new >> 5
    c0 = q & 1

    # =========================================================================
    # 1. MINIMAL ONE-SHOT RECOVER: CAN WE DROP WEIGHT-8 (min_jk = 8, ONLY 12 XORs)?!
    # =========================================================================
    print("=== 1. SEARCHING MINIMAL-BIT ONE-SHOT RECOVER (DROPPING WEIGHT 8!!) ===")
    av8 = np.arange(256, dtype=np.int64)
    b8 = [(av8 >> i) & 1 for i in range(8)]

    for lbits in (1, 2, 3, 4):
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

        # Build D8 (12 XOR terms, min wt = 16!)
        #   wt 512: (6,7) [1]
        #   wt 256: (5,7) [1]
        #   wt 128: (4,7), (5,6) [2]
        #   wt 64:  (3,7), (4,6) [2]
        #   wt 32:  (2,7), (3,6), (4,5) [3]
        #   wt 16:  (1,7), (2,6), (3,5) [3]
        D8 = np.zeros(256, dtype=np.int64)
        for j in range(8):
            for k in range(j + 1, 8):
                if j + k >= 8:
                    D8 += (b8[j] ^ b8[k]) << (j + k - 4)
        # Note: 16*A8 - D_exact = (A8^2 + A8) / 16!
        # Wait: A8 / 16 = 8*b7 + 4*b6 + 2*b5 + b4 + ...!
        # So subtracting 8*b7 (or 16*b7) compensates +A8/16!
        # AND cubic is (2*s - 1) * cmag!
        # Test subtracting ca7 * b7 (ca7 in {0, 8, 16}) AND various 0-AND / 1-AND / 2-AND cubics!
        hits = []
        for ca7 in (0, 8, 16):
            for cname, cmag, cand_ands in [
                ("0-AND: 16*b7", 16 * b8[7], 0),
                ("0-AND: 16*b7+8*b6", 16 * b8[7] + 8 * b8[6], 0),
                ("1-AND: 16*(b7&b6)", 16 * (b8[7] & b8[6]), 1),
                ("1-AND: 16*(b7&b6)+8*b7", 16 * (b8[7] & b8[6]) + 8 * b8[7], 1),
                ("1-AND: 32*(b7&b6)", 32 * (b8[7] & b8[6]), 1),
                ("2-AND: 16*(b7&b6)+8*(b7&b5)", 16 * (b8[7] & b8[6]) + 8 * (b8[7] & b8[5]), 2),
                ("2-AND: 16*(b7&b6)+16*(b7&b6&b5)", 16 * (b8[7] & b8[6]) + 16 * (b8[7] & b8[6] & b8[5]), 2),
            ]:
                for bias in range(-128, 129, 8):
                    bad = 0
                    for sv in (0, 1):
                        ha = 16 * av8 - D8 - ca7 * b8[7] + (2 * sv - 1) * cmag + bias
                        bad += int(np.sum(active[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                    if bad == 0:
                        hits.append((cand_ands, ca7, cname, bias))
                        break
        print(f"  D8 (12 XORs, NO wt-8!) lbits={lbits}: 0-error hits = {len(hits)}")
        for h_item in hits[:5]:
            print("   ", h_item)

    # Also test dropping weight-16 terms from D8! (i.e. only 0, 1, or 2 of the 3 wt-16 terms (1^7, 2^6, 3^5)!)
    print("\n=== 2. CAN ONE-SHOT RECOVER EVEN DROP SOME WEIGHT-16 TERMS?! ===")
    D9 = np.zeros(256, dtype=np.int64)
    for j in range(8):
        for k in range(j + 1, 8):
            if j + k >= 9:
                D9 += (b8[j] ^ b8[k]) << (j + k - 4)
    w16_terms = [(b8[1] ^ b8[7], "1^7"), (b8[2] ^ b8[6], "2^6"), (b8[3] ^ b8[5], "3^5")]
    # Use lbits=2 (only L_out[4], L_out[5], both >= wt 16!)
    L_top2 = L_out & 48
    val2 = 64 * q + L_top2
    lo2 = np.full((2, 256), -10**9, dtype=np.int64)
    hi2 = np.full((2, 256), 10**9, dtype=np.int64)
    act2 = np.zeros((2, 256), dtype=bool)
    for sv in (0, 1):
        for av in range(256):
            m = (s == sv) & (A8 == av)
            if np.any(m):
                act2[sv, av] = True
                lo2[sv, av] = int(val2[m].max()) - 64
                hi2[sv, av] = int(val2[m].min()) + 63
    for mask16 in range(8):
        D = D9.copy()
        nms = []
        for idx, (arr, nm) in enumerate(w16_terms):
            if (mask16 >> idx) & 1:
                D += arr << 4
                nms.append(nm)
        for ca7 in (0, 16):
            for cname, cmag, cand_ands in [
                ("0-AND: 16*b7", 16 * b8[7], 0),
                ("1-AND: 16*(b7&b6)", 16 * (b8[7] & b8[6]), 1),
                ("1-AND: 32*(b7&b6)", 32 * (b8[7] & b8[6]), 1),
                ("2-AND: 16*(b7&b6)+16*(b7&b6&b5)", 16 * (b8[7] & b8[6]) + 16 * (b8[7] & b8[6] & b8[5]), 2),
            ]:
                for bias in range(-128, 129, 16):
                    bad = 0
                    for sv in (0, 1):
                        ha = 16 * av8 - D - ca7 * b8[7] + (2 * sv - 1) * cmag + bias
                        bad += int(np.sum(act2[sv] & ((ha < lo2[sv]) | (ha > hi2[sv]))))
                    if bad == 0:
                        print(f"    0-ERROR (lbits=2, step 16)! wt16={nms} ca7={ca7} cub=[{cname}] bias={bias}")
                        break

    # =========================================================================
    # 3. EXACT COMPRESSOR AND-COUNTS FOR BEST LIFT & ONE-SHOT RECOVER FORMULAS!
    # =========================================================================
    print("\n=== 3. EXACT COMPRESSOR AND COUNTS ===")
    # LIFT Interface B (D4: 64*A6 - D4 - 48*s - 64 + 64*(t_lo + ~tn_lo)):
    # Wait: remember -48*s = -32*s - 16*s; complementing D4 + 48*s gives constant -1328 - 64 = -1392!
    # Let's check constant offset mod 256 for ALL valid (cs, c0) of D4!
    glo = np.zeros((2, 64), dtype=np.int64)
    ghi = np.zeros((2, 64), dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            m = (s == sv) & (A6 == av)
            glo[sv, av] = q[m].max() - 3
            ghi[sv, av] = q[m].min()
    av6 = np.arange(64, dtype=np.int64)
    b6 = [(av6 >> i) & 1 for i in range(6)]
    D4 = (((b6[4]^b6[5])<<9) + ((b6[3]^b6[5])<<8) + (((b6[2]^b6[5])+(b6[3]^b6[4]))<<7)
          + (((b6[1]^b6[5])+(b6[2]^b6[4]))<<6) + (((b6[0]^b6[5])+(b6[1]^b6[4])+(b6[2]^b6[3]))<<5)
          + (((b6[0]^b6[4])+(b6[1]^b6[3]))<<4))
    print("  Checking ALL (cs, c0) for D4 where (-1328 + c0) has minimal 1-bits!")
    # Note: total complemented weight of D4 is:
    #   2*16 + 3*32 + 2*64 + 2*128 + 1*256 + 1*512 = 32 + 96 + 128 + 256 + 256 + 512 = 1280!
    # Plus cs*s: if cs=-32 -> 1 bit at 32 (-32); if cs=-48 -> 2 bits (-48)!
    for cs in (-48, -32, -16, 0):
        c_neg_s = -cs  # weight of complemented s bits
        for c0_v in range(-128, 129, 4):
            bad = 0
            for sv in (0, 1):
                g = (64 * av6 - D4 + cs * sv + c0_v) >> 6
                bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
            if bad == 0:
                const_tot = c0_v - 1280 - c_neg_s
                # const_tot mod 256 (what enters cols 4,5,6,7 before >>8!):
                rem256 = const_tot % 256
                div256 = const_tot // 256
                if rem256 % 16 == 0:
                    print(f"    D4 0-error: cs={cs:3d}, c0={c0_v:4d} => const={const_tot} = {div256}*256 + {rem256} (bits={bin(rem256>>4)})")

    # Also test D4 with ONE wt-16 term dropped (only 1 of 0^4, 1^3)!
    D5 = D4 - (((b6[0]^b6[4]) + (b6[1]^b6[3])) << 4)
    for nm, extra in [("0^4", (b6[0]^b6[4])<<4), ("1^3", (b6[1]^b6[3])<<4), ("a4", b6[4]<<4), ("a5@32", b6[5]<<5)]:
        for cs in (-48, -32, -16, 0):
            for c0_v in range(-128, 129, 8):
                bad = 0
                for sv in (0, 1):
                    g = (64 * av6 - D5 - extra + cs * sv + c0_v) >> 6
                    bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                if bad == 0:
                    print(f"    D5 + {nm} 0-error! cs={cs}, c0={c0_v}")
                    break

    # Count exact compressor ANDs for:
    # (a) LIFT Interface B (D4, cs=-48, c0=-64 -> rem256=144=128+16, wait check best rem256=0!)
    # Col powers: 4(16), 5(32), 6(64), 7(128), 8(256=T[2]), 9(512=T[3]), 10(1024=T[4]), 11(2048=T[5]), 12(4096=T[6]), 13(8192=k_7)
    # Wait: if rem256 == 0 (const = -5*256 or -6*256), we just subtract 5 or 6 from T[2..6] (which is adding 26 or 27 mod 32, or just flipping bits of T[2..6] before/after?!)
    cols_lift_B = {4: 3, 5: 4, 6: 5, 7: 5, 8: 3, 9: 3, 10: 2, 11: 2, 12: 1}  # cols 4..12 with T[2..6] INCLUDED!
    ands_B, det_B = count_compressor_ands(cols_lift_B, 8, 13)
    print(f"\n  LIFT Interface B FUSED (T[2..6] -> k_7, assuming rem256=0): {ands_B} ANDs!")
    for d in det_B: print(f"    col 2^{d[0]:2d}: in={d[1]}, cin={d[2]}, tot={d[3]} -> ANDs={d[4]}")

    cols_lift_A = {4: 3, 5: 4, 6: 4, 7: 4, 8: 3, 9: 3, 10: 2, 11: 2, 12: 1}  # Interface A (q_lo instead of t_lo+~tn_lo), PLUS 2 ANDs for T[0..1]
    ands_A, det_A = count_compressor_ands(cols_lift_A, 8, 13)
    print(f"\n  LIFT Interface A FUSED (T[2..6] -> k_7, +2 ANDs for T[0..1]): {ands_A} + 2 = {ands_A+2} ANDs!")

if __name__ == "__main__":
    main()
