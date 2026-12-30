# SPDX-License-Identifier: Apache-2.0
"""Check exact minimum AND count for:
  1. L=7 k7 ALONE when T_new[5..6]==0: C_00(s, A5_new, c0) -> exact bipolar / algebraic formula!
  2. L=6 (j61_L6_h6_4q2and_Hge0_cap60 AND p0.npy): exact forward (A6 & BOTH-SIDES A7) AND reverse (A8_new) formulas!
  3. L=7 AND L=6: check if C[1] ALONE on (s, A7_new, L[6], c0) has any smaller bipolar formula (mod 4 only? No, parity of floor)!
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


def exact_compressor_cost(col_bits, const_rem, min_col, max_col):
    tot_ands = 0
    carries = 0
    for p in range(min_col, max_col + 1):
        k = col_bits.get(p, 0) + carries
        cb = (const_rem >> p) & 1
        tot_ands += k // 2
        carries = (k + cb) // 2
    return tot_ands, carries


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H7 = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    T = p7 >> 7; L = p7 & 127
    h = H7[T + 4096]; C = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + C
    s = (T < 0).astype(np.int64)
    Mn = np.where(T_new < 0, ~T_new, T_new)
    c0 = C & 1
    k7 = ((T & 127) + C) >> 7

    # 1. Analyze C_00(s, A5_new, c0) when T_new[5..6] == 00!
    print("=== 1. L=7 k7 ALONE: C_00(s, A5_new, c0) when T_new[5..6] == 00 ===")
    low_m = ((T_new & 96) == 0)
    Tn_lo = T_new[low_m] & 31
    A5n_lo = Mn[low_m] >> 7
    s_lo = s[low_m]; c0_lo = c0[low_m]; C_lo = C[low_m]; k7_lo = k7[low_m]
    # Check if C_00 itself (NOT just k7) is uniquely determined by (s, A5_new, c0)!
    # Note: for k7 = [T_new[0..4] < C_00], we only need C_00(s, A5_new, c0) to separate k7=0 from k7=1!
    lo_c = np.full((2, 32, 2), 0); hi_c = np.full((2, 32, 2), 32)
    c_min = np.full((2, 32, 2), 99); c_max = np.full((2, 32, 2), -99)
    for sv in (0, 1):
        for av in range(32):
            for cv in (0, 1):
                m = (s_lo == sv) & (A5n_lo == av) & (c0_lo == cv)
                if not np.any(m): continue
                c_min[sv, av, cv] = int(C_lo[m].min())
                c_max[sv, av, cv] = int(C_lo[m].max())
                m1 = m & (k7_lo == 1)
                m0 = m & (k7_lo == 0)
                if np.any(m1): lo_c[sv, av, cv] = int(Tn_lo[m1].max()) + 1
                if np.any(m0): hi_c[sv, av, cv] = int(Tn_lo[m0].min())
    print(f"  Max span of C_lo per (s, A5_new, c0): {int((c_max - c_min).max())}")
    print(f"  Valid separator exists (lo_c <= hi_c)? {bool(np.all(lo_c <= hi_c))}")
    # EVEN BETTER: check if separator C_00 exists WITHOUT c0 (only (s, A5_new)!!):
    lo_nc = np.full((2, 32), 0); hi_nc = np.full((2, 32), 32)
    for sv in (0, 1):
        for av in range(32):
            m = (s_lo == sv) & (A5n_lo == av)
            if not np.any(m): continue
            m1 = m & (k7_lo == 1); m0 = m & (k7_lo == 0)
            if np.any(m1): lo_nc[sv, av] = int(Tn_lo[m1].max()) + 1
            if np.any(m0): hi_nc[sv, av] = int(Tn_lo[m0].min())
    bad_nc = np.argwhere(lo_nc > hi_nc)
    print(f"  Without c0: conflicts (lo_nc > hi_nc) = {len(bad_nc)} pairs (s, A5): {bad_nc[:8].tolist()}")
    # Wait: print exact (lo_c, hi_c) for all (s, A5, c0) where c0 matters!
    # Check bipolar formula for C_00_half = C_00 >> 1 (so C_00 = 2*C_00_half + c0, OR C_00 directly)!
    # Notice: when T_new[0] = Tn_lo & 1, comparing Tn_lo < C_00:
    #   Tn_lo < 2*H + c0  <=>  (Tn_lo >> 1) < H  OR  ((Tn_lo >> 1) == H AND (Tn_lo & 1) == 0 AND c0 == 1)!
    #   Wait: Tn_lo & 1 = T_new[0], c0 = carry[0] ^ T_new[0]!
    #   So (Tn_lo & 1) == 0 AND c0 == 1  <=>  T_new[0] == 0 AND carry[0] == 1  <=>  (~T_new[0]) & carry[0]!!
    #   AND THAT IS LITERALLY JUST 4-BIT SUBTRACTION BORROW: (T_new[1..4] - H - ((~T_new[0]) & carry[0])) < 0!!
    # CHECK IF H(s, A5_new) (ONLY 6 BITS: s + A5_new!! NO c0!! NO L_out!! ONLY 4 BITS OUTPUT `0..16`!!) WORKS!!
    lo_H = np.full((2, 32), 0); hi_H = np.full((2, 32), 16)
    for sv in (0, 1):
        for av in range(32):
            for cv in (0, 1):
                # Need lo_c <= 2*H + cv <= hi_c  =>  ceil((lo_c - cv)/2) <= H <= floor((hi_c - cv)/2)
                l_req = (lo_c[sv, av, cv] - cv + 1) // 2
                h_req = (hi_c[sv, av, cv] - cv) // 2
                lo_H[sv, av] = max(lo_H[sv, av], l_req)
                hi_H[sv, av] = min(hi_H[sv, av], h_req)
    print(f"  Pure 6-bit H(s, A5_new) [NO c0!!] separator exists (lo_H <= hi_H)? {bool(np.all(lo_H <= hi_H))} "
          f"(bad={int(np.sum(lo_H > hi_H))})")
    if np.all(lo_H <= hi_H):
        print("  OMG!! k7 ONLY NEEDS A 4-BIT FUNCTION H(s, A5_new) (NO c0! NO L_out! ONLY 64 ROWS!!):")
        for sv in (0, 1):
            print(f"    s={sv} lo_H={lo_H[sv].tolist()}")
            print(f"    s={sv} hi_H={hi_H[sv].tolist()}")
        # Search tiny bipolar formula for H(s, A5_new) in [0..16]!
        av5 = np.arange(32, dtype=np.int64); b5 = [(av5 >> i) & 1 for i in range(5)]
        # A5^2 / 64 ~ H (max 31^2/64 = 15.0). (A5^2 + A5)/2 = 16*A5 - sum_{j<k} (b_j^b_k)*2^(j+k-1)
        # Divide by 32 -> H = (16*A5 - D + c0) >> 5!
        D5_hi = ((b5[3]^b5[4])<<6) + ((b5[2]^b5[4])<<5) + (((b5[1]^b5[4])+(b5[2]^b5[3]))<<4)
        w8 = [(b5[0]^b5[4], "0^4"), (b5[1]^b5[3], "1^3")]
        hits_H = []
        for m8 in range(4):
            n8 = m8.bit_count()
            d8 = sum(w8[i][0] << 3 for i in range(2) if (m8 >> i) & 1)
            D = D5_hi + d8
            comp_wt = 128 + 8*n8
            for cs in (-32, -24, -16, -8, 0, 8, 16, 24, 32):
                for bias in range(-32, 33, 4):
                    ok = True
                    for sv in (0, 1):
                        H_pred = (16 * av5 - D + cs * sv + bias) >> 5
                        if not np.all((H_pred >= lo_H[sv]) & (H_pred <= hi_H[sv])):
                            ok = False; break
                    if ok:
                        const_tot = bias - comp_wt + (cs if cs < 0 else 0)
                        rem32 = const_tot % 32
                        s_bits = abs(cs) // 8
                        cb = {3: n8 + (1 if (abs(cs) & 8) else 0),
                              4: 1 + 2 + (1 if (abs(cs) & 16) else 0),
                              5: 1 + 1 + (1 if (abs(cs) & 32) else 0),
                              6: 2, 7: 1, 8: 1}
                        min_c = 3 if (cb[3] > 0 or (rem32 & 8)) else 4
                        ac32, cout = exact_compressor_cost(cb, rem32, min_c, 4)
                        ah, _ = exact_compressor_cost(cb, rem32, min_c, 8)
                        hits_H.append((ah, ac32, cout, m8, cs, bias, const_tot, rem32))
                        break
        hits_H.sort()
        print("  H(s, A5_new) bipolar hits (all_ANDs, c32_ANDs, cout, m8, cs, bias, const, rem32):")
        for x in hits_H[:8]:
            print("   ", x)

    # 2. Check L=6 (j61_L6_h6_4q2and_Hge0_cap60 AND p0.npy) exact forward A6 & reverse A8_new!
    print("\n=== 2. L=6 [j61_L6_h6_4q2and_Hge0_cap60] & [p0.npy] VERIFY EXACT FORMULAS ===")
    _, sq, c3 = formula(0)
    H_p0 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db_p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_p0 = np.unique(db_p0["p"].astype(np.int64))
    H_l6 = np.load(CURVE / "H_j61_L6_h6_4q2and_Hge0_cap60.npy")
    for nm, H6, p6 in [("j61_L6_h6_4q2and_Hge0_cap60", H_l6, p7), ("council58 p0.npy", H_p0, p_p0)]:
        T6 = p6 >> 6; L6 = p6 & 63
        h6 = H6[T6 + 8192]; q6 = (L6 + h6) >> 6; L6_out = (L6 + h6) & 63; T6n = T6 + q6
        s6 = (T6 < 0).astype(np.int64)
        M6 = np.where(T6 < 0, ~T6, T6); M6n = np.where(T6n < 0, ~T6n, T6n)
        c0_6 = q6 & 1; c1_6 = (q6 >> 1) & 1; qhi_6 = q6 >> 2
        # Check BOTH-SIDES A7 formula: (16, 9, 4, m64=3, m32=7, c0=-224, const=-2752, rem512=320)
        for side, Mc in [("T_old", M6), ("T_new", M6n)]:
            A7 = Mc >> 6
            b = [(A7 >> i) & 1 for i in range(7)]
            # exact D7: hi (j+k>=8) + m64=3 (1^6, 2^5) + m32=7 (0^6, 1^5, 2^4)
            # Wait: check sign! (64*A7 - D + c0) >> 7 == g7!
            # So S = 64*A7 + 256*(~c0) + 512*(~c1) + (comp_wt - D) + const_tot -> >> 9 == q_hi!
            #Wait: check! q_hi = (g7 + c0 + 2*c1)? No, g7 <= q <= g7 + 3 => q = g7 + ((c0 + 2*c1 - g7) mod 4)
            # => q_hi = (q - c0 - 2*c1)/4 = floor((g7 + 3 - c0 - 2*c1)/4) = floor((128*g7 + 384 - 128*c0 - 256*c1)/512)
            # Wait: 128*(~c0) + 256*(~c1) = 384 - 128*c0 - 256*c1!
            # So S = 64*A7 + (comp_wt - D) + 128*(~c0) + 256*(~c1) + const_tot -> S >> 9 == q_hi!!
            D = (
                ((b[5]^b[6])<<10) + ((b[4]^b[6])<<9) + (((b[3]^b[6])+(b[4]^b[5]))<<8)
                + (((b[2]^b[6])+(b[3]^b[5]))<<7)
                + (((b[1]^b[6])+(b[2]^b[5]))<<6)
                + (((b[0]^b[6])+(b[1]^b[5])+(b[2]^b[4]))<<5)
            )
            comp_wt = 1024 + 512 + 512 + 256 + 128 + 96
            S = 64 * A7 + (comp_wt - D) + 128 * (1 - c0_6) + 256 * (1 - c1_6) + (-224 - comp_wt)
            # Wait: check! In probe_k7_and_champions, g = (64*A7 - D + (-224)) >> 7, so 128*g <= 64*A7 - D - 224 < 128*g + 128!
            # Adding 384 - 128*c0 - 256*c1 gives 128*(g + 3 - c0 - 2*c1) <= S < 128*(g + 4 - c0 - 2*c1)!
            # Since g <= q <= g+3, q_hi = (g + 3 - c0 - 2*c1) >> 2 = S >> 9!!
            err = int(np.sum((S >> 9) != qhi_6))
            print(f"  [{nm}] BOTH-SIDES A7 on {side}: errors={err}, c_into_512 range=[{int(((S - (S & ~511)) + 0).min()) if False else int(((S - ((A7>>3)<<9))>>9).min())}]")
        # Also verify X_rec (lbits=3, (2s-1)*(16*b7+8*b6), bias=16, rem128=16) on BOTH L=6 tables!
        A8n = M6n >> 5
        b8 = [(A8n >> i) & 1 for i in range(8)]
        D8 = sum((b8[j]^b8[k]) << (j+k-4) for j in range(8) for k in range(j+1, 8) if j+k >= 7)
        s_term = (2*s6 - 1)*(16*b8[7] + 8*b8[6])
        ha = 16*A8n - D8 + s_term + 16
        # X_rec = ha + 64 - 64*c0 - (L_out & 56) -> >> 7 == q >> 1!
        X = ha + 64 - 64*c0_6 - (L6_out & 56)
        err_x = int(np.sum((X >> 7) != (q6 >> 1)))
        print(f"  [{nm}] L6 REV X_rec (A8_new, 17-AND) errors={err_x}!")

if __name__ == "__main__":
    main()
