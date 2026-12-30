# SPDX-License-Identifier: Apache-2.0
"""Find the EXACT minimum-AND bipolar/algebraic formulas (INCLUDING constant bits!) for LIFT and RECOVER."""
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

def exact_compressor_cost(col_bits, const_rem, min_col, out_col, max_col):
    """Exact AND count for summing `col_bits[p]` bits at 2^p plus constant `const_rem` (non-negative int
    representing extra 1-bits at powers min_col..out_col-1), discarding sum bits below `out_col`,
    and computing sum bits at `out_col..max_col` (with carry out into max_col+1 as top bit).
    NOTE: Adding a constant bit `1` to a column with `k` variable bits:
      - If k is ODD (e.g. k=3): (x1+x2+x3+1)>>1 = maj(x1,x2,x3) + (x1^x2^x3) -> 1 AND (same as k=3!), outputs 2 carries!
      - If k is EVEN (e.g. k=2): (x1+x2+1)>>1 = x1|x2 = 1 AND (same as k=2!), outputs 1 carry!
      - In general: for k variable bits + 1 constant bit:
        - if k == 0: 0 ANDs, 0 carries (just flips sum bit if at >= out_col!)
        - if k == 1: 0 ANDs, 1 carry (= x itself!)
        - if k == 2: 1 AND (x1|x2), 1 carry!
        - if k == 3: 1 AND (maj), 2 carries (maj and xor)!
        - if k >= 2: reduce (k-1) bits? Actually:
          If k is EVEN: (k bits + 1) -> reduce k-2 bits via (k-2)/2 FAs -> leaves 2 bits + 1 -> 1 OR (1 AND) -> total k/2 ANDs, k/2 carries!
          If k is ODD:  (k bits + 1) -> reduce k-1 bits via (k-1)/2 FAs -> leaves 1 bit + 1 -> 1 free carry (0 ANDs!) -> total (k-1)/2 ANDs, (k+1)/2 carries!!
    WAIT A SECOND! CHECK THAT IDENTITY!!
      k=1 + const 1: 0 ANDs, 1 carry! (x + 1 -> sum ~x, carry x!)
      k=2 + const 1: 1 AND (x|y), 1 carry!
      k=3 + const 1: 1 AND (maj), 2 carries (maj, x^y^z)!
      k=4 + const 1: FA(x0,x1,x2)->(s,c1) [1], HA_plus1(s,x3)->c2=s|x3 [1]: 2 ANDs, 2 carries!
      k=5 + const 1: FA(x0,x1,x2)->(s1,c1) [1], FA(s1,x3,x4)->(s2,c2) [1], +1->carry s2 [0]: 2 ANDs, 3 carries!
    EXACT RULE:
      With const_bit = 0: ANDs = k // 2, carries = k // 2.
      With const_bit = 1: ANDs = k // 2, carries = (k + 1) // 2 !!
    """
    tot_ands = 0
    carries = 0
    for p in range(min_col, max_col + 1):
        k = col_bits.get(p, 0) + carries
        cb = (const_rem >> p) & 1
        ands = k // 2
        cout = (k + cb) // 2
        tot_ands += ands
        carries = cout
    return tot_ands, carries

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
    # 1. EXACT LIFT FORMULAS ON (s, A6) — MINIMIZE EXACT AND COUNT!
    # =========================================================================
    print("=== 1. MINIMIZING EXACT AND COUNT FOR LIFT (6+2 INTERFACE B & A) ===")
    glo = np.zeros((2, 64), dtype=np.int64)
    ghi = np.zeros((2, 64), dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            m = (s == sv) & (A6 == av)
            glo[sv, av] = q[m].max() - 3
            ghi[sv, av] = q[m].min()

    av6 = np.arange(64, dtype=np.int64)
    b6 = [(av6 >> i) & 1 for i in range(6)]
    D6 = ((b6[4]^b6[5])<<9) + ((b6[3]^b6[5])<<8) + (((b6[2]^b6[5])+(b6[3]^b6[4]))<<7) + (((b6[1]^b6[5])+(b6[2]^b6[4]))<<6)
    # Candidate extra terms at wt 32 and wt 16 (all subtracted via ~x - 1, or added!):
    w32_cands = [(b6[0]^b6[5], "0^5"), (b6[1]^b6[4], "1^4"), (b6[2]^b6[3], "2^3")]
    w16_cands = [(b6[0]^b6[4], "0^4"), (b6[1]^b6[3], "1^3"), (b6[4], "a4"), (b6[5], "a5")]
    # Wait: test ALL subsets of w32 (8) x ALL subsets of w16 (16) x cs in {-64,-48,-32,-16,0} x c0!
    best_lift_B = []
    best_lift_A = []
    for m32 in range(8):
        n32 = m32.bit_count()
        if n32 < 2: continue
        d32 = sum(w32_cands[i][0] << 5 for i in range(3) if (m32 >> i) & 1)
        nms32 = [w32_cands[i][1] for i in range(3) if (m32 >> i) & 1]
        for m16 in range(16):
            n16 = m16.bit_count()
            if n16 > 3: continue
            d16 = sum(w16_cands[i][0] << 4 for i in range(4) if (m16 >> i) & 1)
            nms16 = [w16_cands[i][1] for i in range(4) if (m16 >> i) & 1]
            D = D6 + d32 + d16
            comp_wt = (1*512 + 1*256 + 2*128 + 2*64) + n32 * 32 + n16 * 16
            for cs in (-64, -48, -32, -16, 0):
                # Number of s bits: cs=-64 -> 1 bit at 64; cs=-48 -> 1@32 + 1@16; cs=-32 -> 1@32; cs=-16 -> 1@16
                s_bits = {4: 0, 5: 0, 6: 0}
                if cs == -64: s_bits[6] = 1
                elif cs == -48: s_bits[5] = 1; s_bits[4] = 1
                elif cs == -32: s_bits[5] = 1
                elif cs == -16: s_bits[4] = 1
                for c0_v in range(-128, 129, 16):
                    bad = 0
                    for sv in (0, 1):
                        g = (64 * av6 - D + cs * sv + c0_v) >> 6
                        bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                    if bad == 0:
                        const_tot = c0_v - comp_wt + cs  # because -cs*s = +|cs|*(~s) - |cs| = +|cs|*(~s) + cs!
                        rem256 = const_tot % 256
                        # Interface B (with T[2..6] fused, cols 4..12 -> carry out into col 13 = k_7):
                        cb_B = {
                            4: n16 + s_bits[4],
                            5: n32 + s_bits[5],
                            6: 1 + 2 + s_bits[6] + 2,  # a0, 2 XORs, s, t_lo[0], ~tn_lo[0]
                            7: 1 + 2 + 2,              # a1, 2 XORs, t_lo[1], ~tn_lo[1]
                            8: 1 + 1 + 1,              # a2, 1 XOR, T[2]
                            9: 1 + 1 + 1,              # a3, 1 XOR, T[3]
                            10: 1 + 1,                 # a4, T[4]
                            11: 1 + 1,                 # a5, T[5]
                            12: 1,                     # T[6]
                        }
                        # Also C_hi alone (cols 4..11, NO T[2..6]):
                        cb_chi = {k: v for k, v in cb_B.items() if k <= 11}
                        cb_chi[8] -= 1; cb_chi[9] -= 1; cb_chi[10] -= 1; cb_chi[11] -= 1
                        min_c = 4 if (cb_B[4] > 0 or (rem256 & 16)) else 5
                        ands_fused, _ = exact_compressor_cost(cb_B, rem256, min_c, 8, 12)
                        ands_chi, _ = exact_compressor_cost(cb_chi, rem256, min_c, 8, 11)
                        best_lift_B.append((ands_chi, ands_fused, nms32, nms16, cs, c0_v, const_tot, rem256))
                        # Interface A (q_lo: 1 bit at col 6, 1 bit at col 7):
                        cb_qhi = dict(cb_chi); cb_qhi[6] -= 1; cb_qhi[7] -= 1
                        ands_qhi, _ = exact_compressor_cost(cb_qhi, rem256, min_c, 8, 11)
                        best_lift_A.append((ands_qhi, nms32, nms16, cs, c0_v, rem256))
    best_lift_B.sort()
    best_lift_A.sort()
    print(f"  Total 0-error LIFT formulas found: {len(best_lift_B)}")
    print("  Top 6 for Interface B (C_hi_ANDs, Fused_T2..6_ANDs, w32, w16, cs, c0, const, rem256):")
    for x in best_lift_B[:6]:
        print("   ", x)
    print("  Top 6 for Interface A (q_hi_ANDs, w32, w16, cs, c0, rem256):")
    for x in best_lift_A[:6]:
        print("   ", x)

    # =========================================================================
    # 2. EXACT ONE-SHOT RECOVER FORMULAS ON (s, A8, L_top, c0) — INCLUDING lbits=1!
    # =========================================================================
    print("\n=== 2. MINIMIZING EXACT AND COUNT FOR ONE-SHOT RECOVER (q[1] AND q[1..6]) ===")
    av8 = np.arange(256, dtype=np.int64)
    b8 = [(av8 >> i) & 1 for i in range(8)]
    D8 = np.zeros(256, dtype=np.int64)
    for j in range(8):
        for k in range(j + 1, 8):
            if j + k >= 8:
                D8 += (b8[j] ^ b8[k]) << (j + k - 4)
    w8_cands = [(b8[0]^b8[7], "0^7"), (b8[1]^b8[6], "1^6"), (b8[2]^b8[5], "2^5"), (b8[3]^b8[4], "3^4")]
    # Complemented weight of D8:
    #   512*1 + 256*1 + 128*2 + 64*2 + 32*3 + 16*3 = 512+256+256+128+96+48 = 1296!
    cub_opts = [
        ("0-AND:16b7+8b6", 16*b8[7] + 8*b8[6], 0, {3: 1, 4: 1}, -24),  # (2s-1)*(16b7+8b6) = 16*(b7^~s)+8*(b6^~s) - 24 + ... WAIT CHECK!
        ("1-AND:16b76+8b7", 16*(b8[7]&b8[6]) + 8*b8[7], 1, {3: 1, 4: 1}, -24),
        ("1-AND:16b76", 16*(b8[7]&b8[6]), 1, {4: 1}, -16),
        ("2-AND:16b76+8b75", 16*(b8[7]&b8[6]) + 8*(b8[7]&b8[5]), 2, {3: 1, 4: 1}, -24),
        ("2-AND:16b76+16b765", 16*(b8[7]&b8[6]) + 16*(b8[7]&b8[6]&b8[5]), 2, {4: 2}, -32),
    ]
    # WAIT CHECK SIGN IDENTITY FOR (2*s - 1)*x!
    # If x in {0, 1}, s in {0, 1}:
    #   s=0: -x  = (~x) - 1
    #   s=1: +x  = x
    #   Notice: (2*s - 1)*x = (x ^ ~s) - ~s !!
    #   CHECK:
    #     s=0 (~s=1): (x^1) - 1 = ~x - 1 = -x!
    #     s=1 (~s=0): (x^0) - 0 = +x!
    #   **AHA!! (2*s - 1)*x == (x ^ ~s) - (~s) = (x ^ ~s) + s - 1!!**
    #   So (2*s - 1)*(16*x + 8*y) = 16*(x ^ ~s) + 8*(y ^ ~s) + 24*s - 24!! (It ALSO adds +24*s!)
    #   Good thing we checked!! Let's include those s bits accurately!
    best_rec = []
    for lbits in (1, 2, 3):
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
        # L_top = sum_{i=6-lbits..5} L_out[i]*2^i; -L_top = sum (~L_out[i])*2^i - mask_L!
        l_cols = {i: 1 for i in range(6 - lbits, 6)}
        for m8 in range(16):
            n8 = m8.bit_count()
            D = D8 + sum(w8_cands[i][0] << 3 for i in range(4) if (m8 >> i) & 1)
            nms8 = [w8_cands[i][1] for i in range(4) if (m8 >> i) & 1]
            comp_wt = 1296 + n8 * 8 + mask_L
            for cname, cmag, c_ands, c_cols, c_off in cub_opts:
                for bias in range(-64, 65, 4):
                    bad = 0
                    for sv in (0, 1):
                        ha = 16 * av8 - D + (2 * sv - 1) * cmag + bias
                        bad += int(np.sum(active[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                    if bad == 0:
                        # (2s-1)*(16*x+8*y) = 16*(x^~s)+8*(y^~s) + 16*s + 8*s - 24 -> adds 1 bit of s per cub term!
                        # Actually check: for 16*x: 1 bit (x^~s) + 1 bit s at col 4, offset -16!
                        # WAIT: (2*s-1)*x = 2*(s & x) - x? No, (x ^ ~s) + s - 1 uses 0 ANDs, 2 bits at that col!
                        # Whereas (s & x) - (~s & x) is worse.
                        # Better: (2*s - 1)*(16*x + 8*y) = 16*(x^~s) + 8*(y^~s) + 16*s + 8*s - 24!
                        const_tot = bias - comp_wt + c_off
                        rem128 = const_tot % 128
                        if rem128 % 8 != 0:
                            continue
                        cb = {
                            3: n8 + l_cols.get(3, 0) + 2 * c_cols.get(3, 0),
                            4: 1 + 3 + l_cols.get(4, 0) + 2 * c_cols.get(4, 0),
                            5: 1 + 3 + l_cols.get(5, 0),
                            6: 1 + 2 + 1,  # a2, 2 XORs, ~c0
                            7: 1 + 2,      # a3, 2 XORs
                            8: 1 + 1,      # a4, 1 XOR
                            9: 1 + 1,      # a5, 1 XOR
                            10: 1,         # a6
                            11: 1,         # a7
                        }
                        min_c = 3 if (cb[3] > 0 or (rem128 & 8)) else 4
                        ands_q1, _ = exact_compressor_cost(cb, rem128, min_c, 7, 6)  # ONLY cols min_c..6!
                        ands_all, _ = exact_compressor_cost(cb, rem128, min_c, 7, 11)
                        best_rec.append((ands_q1 + c_ands, ands_all + c_ands, lbits, nms8, cname, bias, const_tot, rem128))
                        break
    best_rec.sort()
    print(f"  Total 0-error ONE-SHOT RECOVER formulas found: {len(best_rec)}")
    print("  Top 8 (q1_ANDs, full_q_ANDs, lbits, w8, cub, bias, const, rem128):")
    for x in best_rec[:8]:
        print("   ", x)

if __name__ == "__main__":
    main()
