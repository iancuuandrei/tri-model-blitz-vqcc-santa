# SPDX-License-Identifier: Apache-2.0
"""Ultra-fast (2-second) bucketed probe of ALL o35_curve champion tables + p0.npy:
  1. Verify exact LIFT & RECOVER properties on:
       - j61_L7_h5_4q2and_Hge0_cap60 (L=7 champion, BUD=155.96 T)
       - j61_L6_h6_4q2and_Hge0_cap60 (L=6 champion, BUD=158.83 T)
       - j61_L6_h3_i7_4q2and_nocap   (L=6 nocap champion, BUD=156.45 T)
       - council58 p0.npy            (L=6 original p0.npy)
  2. Check exact k7 = [T_new[0..6] < C] structure on T_new!
  3. Check exact BOTH-SIDES A6 (L=7) and A7 (L=6) bipolar AND counts!
  4. Check exact lbits=1 (L[6] only!) bipolar AND counts for L=7 C>>1!
  5. Check exact L=7 7+3 and L=6 6+3 bipolar AND counts!
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, json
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


def analyze_l7_table(name, H7, p7):
    T = p7 >> 7; L = p7 & 127
    h = H7[T + 4096]; C = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + C
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    sf = int(np.sum((T < 0) != (T_new < 0)))
    k7 = ((T & 127) + C) >> 7
    k7_chk = ((T_new & 127) < C).astype(np.int64)
    assert np.array_equal(k7, k7_chk), "k7 identity failed!"
    print(f"\n==================== L=7 [{name}] ====================")
    print(f"  H=[{h.min()}, {h.max()}], C=[{C.min()}, {C.max()}], sign_flips={sf}, "
          f"Pr(k7=1)={k7.mean():.4f}, max(T_new&127 when k7=1)={int((T_new[k7==1]&127).max())}")

    # 1. Forward LIFT on (s, A5 = M>>7)
    A5 = M >> 7
    glo = np.full((2, 32), -999); ghi = np.full((2, 32), 999)
    for sv in (0, 1):
        for av in range(32):
            m = (s == sv) & (A5 == av)
            if np.any(m):
                glo[sv, av] = C[m].max() - 3; ghi[sv, av] = C[m].min()
    av5 = np.arange(32, dtype=np.int64); b5 = [(av5 >> i) & 1 for i in range(5)]
    D5_hi = ((b5[3]^b5[4])<<7) + ((b5[2]^b5[4])<<6) + (((b5[1]^b5[4])+(b5[2]^b5[3]))<<5)
    w16 = [(b5[0]^b5[4], "0^4"), (b5[1]^b5[3], "1^3")]
    w8  = [(b5[0]^b5[3], "0^3"), (b5[1]^b5[2], "1^2")]
    s_opts5 = [("0", lambda sv: 0*b5[4], 0, {}, 0), ("-16*s", lambda sv: -16*sv, 0, {4: 1}, -16),
               ("-32*s", lambda sv: -32*sv, 0, {5: 1}, -32), ("+16*s", lambda sv: 16*sv, 0, {4: 1}, 0)]
    hits_f = []
    for m16 in range(4):
        n16 = m16.bit_count()
        d16 = sum(w16[i][0] << 4 for i in range(2) if (m16 >> i) & 1)
        for m8 in range(4):
            n8 = m8.bit_count()
            d8 = sum(w8[i][0] << 3 for i in range(2) if (m8 >> i) & 1)
            D = D5_hi + d16 + d8
            comp_wt = 256 + 16*n16 + 8*n8
            for sname, sfn, ca, cc, coff in s_opts5:
                for c0_v in range(-64, 65, 8):
                    bad = 0
                    for sv in (0, 1):
                        g = (32 * av5 - D + sfn(sv) + c0_v) >> 5
                        bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                    if bad == 0:
                        const_tot = c0_v - comp_wt + coff
                        rem128 = const_tot % 128
                        cb = {3: n8 + cc.get(3, 0), 4: n16 + cc.get(4, 0), 5: 4 + cc.get(5, 0), 6: 3, 7: 2, 8: 1, 9: 1}
                        min_c = 3 if (cb[3] > 0 or (rem128 & 8)) else (4 if (cb[4] > 0 or (rem128 & 16)) else 5)
                        ac128, cout = exact_compressor_cost(cb, rem128, min_c, 6)
                        aqhi, _ = exact_compressor_cost(cb, rem128, min_c, 9)
                        hits_f.append((aqhi + ca, ac128 + ca, cout, m16, m8, sname, c0_v, const_tot, rem128))
                        break
    hits_f.sort()
    print("  L7 FWD A5 top 4:", hits_f[:4])

    # 2. BOTH-SIDES A6 = M>>6 (NO s!!) bipolar search!
    A6o, A6n = M >> 6, Mn >> 6
    glo6 = np.full(64, -999); ghi6 = np.full(64, 999)
    for Ac in (A6o, A6n):
        for av in range(64):
            m = (Ac == av)
            if np.any(m):
                glo6[av] = max(glo6[av], int(C[m].max()) - 3)
                ghi6[av] = min(ghi6[av], int(C[m].min()))
    av6 = np.arange(64, dtype=np.int64); b6 = [(av6 >> i) & 1 for i in range(6)]
    # (A6^2 + A6)/2 = 32*A6 - sum_{j<k} (b_j^b_k)*2^(j+k-1)  [weights: 9->256, 8->128, 7->64(2), 6->32(2), 5->16(3), 4->8(3)]
    # Wait: q_hi = C>>2 ~ A6^2 / 512 -> (A6^2)/2 = 256*q_hi! So we want g(A6) = floor((32*A6 - D6 + c0)/64) in [glo6, ghi6]!
    # Check: (64*g) = (A6^2)/2 -> g = A6^2 / 128 ~ C (since C max = 32, 63^2/128 = 31.0)! YES!!
    D6_hi = ((b6[4]^b6[5])<<8) + ((b6[3]^b6[5])<<7) + (((b6[2]^b6[5])+(b6[3]^b6[4]))<<6)
    w32_6 = [(b6[1]^b6[5], "1^5"), (b6[2]^b6[4], "2^4")]
    w16_6 = [(b6[0]^b6[5], "0^5"), (b6[1]^b6[4], "1^4"), (b6[2]^b6[3], "2^3")]
    hits_a6 = []
    for m32 in range(4):
        n32 = m32.bit_count()
        d32 = sum(w32_6[i][0] << 5 for i in range(2) if (m32 >> i) & 1)
        for m16 in range(8):
            n16 = m16.bit_count()
            d16 = sum(w16_6[i][0] << 4 for i in range(3) if (m16 >> i) & 1)
            D = D6_hi + d32 + d16
            comp_wt = 256 + 128 + 128 + 32*n32 + 16*n16
            for c0_v in range(-128, 129, 16):
                g = (32 * av6 - D + c0_v) >> 6
                if np.all((g >= glo6) & (g <= ghi6)):
                    const_tot = c0_v - comp_wt
                    rem256 = const_tot % 256
                    # cols: 4(n16), 5(a0 + n32), 6(a1 + 2 + ~c0), 7(a2 + 1 + ~c1), 8(a3 + 1), 9(a4), 10(a5)
                    cb = {4: n16, 5: 1 + n32, 6: 1 + 2 + 1, 7: 1 + 1 + 1, 8: 2, 9: 1, 10: 1}
                    min_c = 4 if (cb[4] > 0 or (rem256 & 16)) else (5 if (cb[5] > 0 or (rem256 & 32)) else 6)
                    ac256, cout = exact_compressor_cost(cb, rem256, min_c, 7)
                    aqhi, _ = exact_compressor_cost(cb, rem256, min_c, 10)
                    hits_a6.append((aqhi, ac256, cout, m32, m16, c0_v, const_tot, rem256))
                    break
    hits_a6.sort()
    print("  L7 BOTH-SIDES A6 [NO s!!] top 4 (qhi, c256, cout, m32, m16, c0, const, rem256):", hits_a6[:4])

    # 3. Reverse C>>1 on (s, A7_new, L_out, c0) for lbits=1, 2, 3!
    A7n = Mn >> 5
    av7 = np.arange(128, dtype=np.int64); b7 = [(av7 >> i) & 1 for i in range(7)]
    D_hi7 = np.zeros(128, dtype=np.int64)
    for j in range(7):
        for k in range(j + 1, 7):
            if j + k >= 7:
                D_hi7 += (b7[j] ^ b7[k]) << (j + k - 2)
    w16_7 = [(b7[0]^b7[6], "0^6"), (b7[1]^b7[5], "1^5"), (b7[2]^b7[4], "2^4")]
    s_opts7 = [
        ("0", lambda sv: 0*b7[6], 0, {}, 0),
        ("+32*s", lambda sv: 32*sv, 0, {5: 1}, 0),
        ("+64*s", lambda sv: 64*sv, 0, {6: 1}, 0),
        ("+96*s", lambda sv: 96*sv, 0, {5: 1, 6: 1}, 0),
        ("+128*s", lambda sv: 128*sv, 0, {7: 1}, 0),
    ]
    hits_r = []
    for lbits in (1, 2, 3):
        mask_L = ((1 << lbits) - 1) << (7 - lbits)
        val = 128 * C + (L_out & mask_L)
        lo_r = np.full((2, 128), -10**9); hi_r = np.full((2, 128), 10**9)
        act = np.zeros((2, 128), dtype=bool)
        for sv in (0, 1):
            for av in range(128):
                m = (s == sv) & (A7n == av)
                if np.any(m):
                    act[sv, av] = True
                    lo_r[sv, av] = int(val[m].max()) - 128
                    hi_r[sv, av] = int(val[m].min()) + 127
        l_cols = {i: 1 for i in range(7 - lbits, 7)}
        for m16 in range(8):
            n16 = m16.bit_count()
            D = D_hi7 + sum(w16_7[i][0] << 4 for i in range(3) if (m16 >> i) & 1)
            comp_wt = (512 + 256 + 256 + 128 + 96) + 16 * n16 + mask_L
            for sname, sfn, ca, cc, coff in s_opts7:
                for bias in range(-128, 129, 16):
                    bad = 0
                    for sv in (0, 1):
                        ha = 32 * av7 - D + sfn(sv) + bias
                        bad += int(np.sum(act[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                    if bad == 0:
                        const_tot = bias - comp_wt + coff
                        rem256 = const_tot % 256
                        cb = {4: n16 + l_cols.get(4, 0), 5: 4 + l_cols.get(5, 0) + cc.get(5, 0),
                              6: 3 + l_cols.get(6, 0) + cc.get(6, 0), 7: 4 + cc.get(7, 0),
                              8: 2, 9: 2, 10: 1, 11: 1}
                        min_c = 4 if (cb[4] > 0 or (rem256 & 16)) else 5
                        ac256, cout = exact_compressor_cost(cb, rem256, min_c, 7)
                        aall, _ = exact_compressor_cost(cb, rem256, min_c, 11)
                        hits_r.append((aall, ac256, cout, lbits, m16, sname, bias, const_tot, rem256))
                        break
    hits_r.sort()
    print("  L7 REV A7_new top 6 (all, c256, cout, lbits, m16, sname, bias, const, rem256):")
    for x in hits_r[:6]:
        print("   ", x)

    # 4. Check k7 = (~T_new[6]) & (~T_new[5]) & [T_new[0..4] < C]!
    #    When T_new[6]=T_new[5]=0, how well does (s, A5_new, T_new[0..4]) alone determine k7?!
    low_m = ((T_new & 96) == 0)
    Tn_lo = T_new[low_m] & 31
    A5n_lo = (Mn[low_m] >> 7)
    s_lo = s[low_m]; k7_lo = k7[low_m]; c0_lo = (C[low_m] & 1); l6_lo = (L_out[low_m] >> 6) & 1
    for desc, key in [
        ("(s, A5_new, T_new[0..4])", (s_lo << 10) | (A5n_lo << 5) | Tn_lo),
        ("(s, A5_new, T_new[0..4], c0)", (s_lo << 11) | (A5n_lo << 6) | (Tn_lo << 1) | c0_lo),
        ("(s, A5_new, T_new[0..4], c0, L6)", (s_lo << 12) | (A5n_lo << 7) | (Tn_lo << 2) | (c0_lo << 1) | l6_lo),
    ]:
        ord_k = np.argsort(key, kind="mergesort")
        ks, vs = key[ord_k], k7_lo[ord_k]
        conf = int(np.sum((ks[1:] == ks[:-1]) & (vs[1:] != vs[:-1])))
        print(f"  L7 k7 (when T_new[5..6]==0) on {desc}: adjacent_conflicts={conf}")


def analyze_l6_table(name, H6, p6):
    T = p6 >> 6; L = p6 & 63
    h = H6[T + 8192]; q = (L + h) >> 6; L_out = (L + h) & 63; T_new = T + q
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    sf = int(np.sum((T < 0) != (T_new < 0)))
    k7 = ((T & 127) + q) >> 7
    print(f"\n==================== L=6 [{name}] ====================")
    print(f"  H=[{h.min()}, {h.max()}], q=[{q.min()}, {q.max()}], sign_flips={sf}, Pr(k7=1)={k7.mean():.4f}")

    # 1. Forward LIFT on (s, A6 = M>>7)
    A6 = M >> 7
    glo = np.full((2, 64), -999); ghi = np.full((2, 64), 999)
    for sv in (0, 1):
        for av in range(64):
            m = (s == sv) & (A6 == av)
            if np.any(m):
                glo[sv, av] = q[m].max() - 3; ghi[sv, av] = q[m].min()
    av6 = np.arange(64, dtype=np.int64); b6 = [(av6 >> i) & 1 for i in range(6)]
    D6_hi = ((b6[4]^b6[5])<<8) + ((b6[3]^b6[5])<<7) + (((b6[2]^b6[5])+(b6[3]^b6[4]))<<6)
    w32 = [(b6[1]^b6[5], "1^5"), (b6[2]^b6[4], "2^4")]
    w16 = [(b6[0]^b6[5], "0^5"), (b6[1]^b6[4], "1^4"), (b6[2]^b6[3], "2^3")]
    s_opts6 = [("0", lambda sv: 0*b6[5], 0, {}, 0), ("-16*s", lambda sv: -16*sv, 0, {4: 1}, -16),
               ("-32*s", lambda sv: -32*sv, 0, {5: 1}, -32), ("-48*s", lambda sv: -48*sv, 0, {4: 1, 5: 1}, -48)]
    hits_f = []
    for m32 in range(4):
        n32 = m32.bit_count()
        d32 = sum(w32[i][0] << 5 for i in range(2) if (m32 >> i) & 1)
        for m16 in range(8):
            n16 = m16.bit_count()
            d16 = sum(w16[i][0] << 4 for i in range(3) if (m16 >> i) & 1)
            D = D6_hi + d32 + d16
            comp_wt = 512 + 32*n32 + 16*n16
            for sname, sfn, ca, cc, coff in s_opts6:
                for c0_v in range(-128, 129, 16):
                    bad = 0
                    for sv in (0, 1):
                        g = (32 * av6 - D + sfn(sv) + c0_v) >> 5
                        bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                    if bad == 0:
                        const_tot = c0_v - comp_wt + coff
                        rem256 = const_tot % 256
                        cb = {4: n16 + cc.get(4, 0), 5: 1 + n32 + cc.get(5, 0), 6: 4, 7: 3, 8: 2, 9: 1, 10: 1}
                        min_c = 4 if (cb[4] > 0 or (rem256 & 16)) else 5
                        ac256, cout = exact_compressor_cost(cb, rem256, min_c, 7)
                        aqhi, _ = exact_compressor_cost(cb, rem256, min_c, 10)
                        hits_f.append((aqhi, ac256, cout, m32, m16, sname, c0_v, const_tot, rem256))
                        break
    hits_f.sort()
    print("  L6 FWD A6 top 4:", hits_f[:4])

    # 2. BOTH-SIDES A7 = M>>6 (NO s!!) bipolar search!
    A7o, A7n = M >> 6, Mn >> 6
    glo7 = np.full(128, -999); ghi7 = np.full(128, 999)
    for Ac in (A7o, A7n):
        for av in range(128):
            m = (Ac == av)
            if np.any(m):
                glo7[av] = max(glo7[av], int(q[m].max()) - 3)
                ghi7[av] = min(ghi7[av], int(q[m].min()))
    av7 = np.arange(128, dtype=np.int64); b7 = [(av7 >> i) & 1 for i in range(7)]
    # A7^2 / 256 ~ q (max 127^2/256 = 63.0). (A7^2 + A7)/2 = 64*A7 - sum (b_j^b_k)*2^(j+k-1), /128 ~ q!
    D7_hi = np.zeros(128, dtype=np.int64)
    for j in range(7):
        for k in range(j + 1, 7):
            if j + k >= 8:
                D7_hi += (b7[j] ^ b7[k]) << (j + k - 1)
    w64_7 = [(b7[1]^b7[6], "1^6"), (b7[2]^b7[5], "2^5"), (b7[3]^b7[4], "3^4")]
    w32_7 = [(b7[0]^b7[6], "0^6"), (b7[1]^b7[5], "1^5"), (b7[2]^b7[4], "2^4")]
    hits_a7 = []
    for m64 in range(8):
        n64 = m64.bit_count()
        d64 = sum(w64_7[i][0] << 6 for i in range(3) if (m64 >> i) & 1)
        for m32 in range(8):
            n32 = m32.bit_count()
            d32 = sum(w32_7[i][0] << 5 for i in range(3) if (m32 >> i) & 1)
            D = D7_hi + d64 + d32
            comp_wt = (1024 + 512 + 512 + 256) + 64*n64 + 32*n32
            for c0_v in range(-256, 257, 32):
                g = (64 * av7 - D + c0_v) >> 7
                if np.all((g >= glo7) & (g <= ghi7)):
                    const_tot = c0_v - comp_wt
                    rem512 = const_tot % 512
                    cb = {5: n32, 6: 1 + n64, 7: 1 + 2 + 1, 8: 1 + 2 + 1, 9: 2, 10: 2, 11: 1, 12: 1}
                    min_c = 5 if (cb[5] > 0 or (rem512 & 32)) else 6
                    ac512, cout = exact_compressor_cost(cb, rem512, min_c, 8)
                    aqhi, _ = exact_compressor_cost(cb, rem512, min_c, 12)
                    hits_a7.append((aqhi, ac512, cout, m64, m32, c0_v, const_tot, rem512))
                    break
    hits_a7.sort()
    print("  L6 BOTH-SIDES A7 [NO s!!] top 4 (qhi, c512, cout, m64, m32, c0, const, rem512):", hits_a7[:4])


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H_l7_champ = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    analyze_l7_table("j61_L7_h5_4q2and_Hge0_cap60", H_l7_champ, p7)

    # Also check L=6 j61_L6_h6_4q2and_Hge0_cap60 and council58 p0.npy!
    H_l6_champ = np.load(CURVE / "H_j61_L6_h6_4q2and_Hge0_cap60.npy")
    analyze_l6_table("j61_L6_h6_4q2and_Hge0_cap60", H_l6_champ, p7)

    _, sq, c3 = formula(0)
    H_p0 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db_p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_p0 = np.unique(db_p0["p"].astype(np.int64))
    analyze_l6_table("council58 p0.npy", H_p0, p_p0)

if __name__ == "__main__":
    main()
