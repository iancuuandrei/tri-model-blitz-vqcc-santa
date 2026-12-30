# SPDX-License-Identifier: Apache-2.0
"""Verify exact ANF formulas for DIV1_hyb(K=5, F1=6) j=6 cross repayment of c2_7 (0 T!)
and j=8 1-CCZ repayment of c2_8 (0.50 T!) across all 2^8 = 256 states of (s1..s8)."""
import numpy as np


def anf_from_tt(tt, names):
    n = len(names)
    a = np.array(tt, dtype=np.int64).copy()
    for i in range(n):
        step = 1 << i
        for j in range(0, 1 << n, step * 2):
            a[j + step : j + 2 * step] ^= a[j : j + step]
    terms = []
    for mask in range(1 << n):
        if a[mask]:
            terms.append("1" if mask == 0 else "*".join(names[i] for i in range(n) if (mask >> i) & 1))
    return terms


def maj(a, b, c):
    return (a & b) ^ (a & c) ^ (b & c)


names = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"]

for cm in ("s", "1ms"):
    print(f"=== EXACT ANF VERIFICATION FOR cm = '{cm}' ===")
    tt_c1_7 = []
    tt_c2_7 = []
    tt_c2_7_rem = []  # c2_7 ^ (s6 ^ s7) * (rm1_post5_bit)
    tt_c1_8 = []
    tt_c2_8 = []
    tt_c2_8_rem = []
    for m in range(256):
        s = {i + 1: (m >> i) & 1 for i in range(8)}
        b = {i: 1 ^ s[i] for i in range(1, 6)}
        # Post j=5:
        # r[-2]_post5 = 1 ^ s3 ^ s4
        # r[-1]_post5 = 1 ^ s2 ^ (s3*s4 ^ s3*s5 ^ s4*s5)
        c1_5 = maj(s[5], b[3], b[4])
        rm1_p5 = s[2] ^ s[3] ^ s[4] ^ c1_5  # = 1 ^ s2 ^ (s3*s4 ^ s3*s5 ^ s4*s5)
        rm2_p5 = 1 ^ s[3] ^ s[4]
        # j=6 (framed by 1^s6, cin = s6):
        f6 = 1 ^ s[6]
        c1_6 = maj(b[3], (1 ^ s[5] ^ s[4]) ^ f6, s[6])
        c2_6 = maj(b[2], rm2_p5 ^ f6, c1_6)
        # Note: inside undo_j6 (after c.flip(tgt6) and before upper adder):
        #   s_top = tgt6[-1] = ~post_top(framed) = ~(s7 ^ (1^s6)) = s6 ^ s7!
        #   tgt6[2] = ~post_2(framed) = ~( (rm1_p5 ^ f6) ^ b[1] ^ c2_6 ) = rm1_p5 ^ s6 ^ b[1] ^ c2_6
        #   w_c2 = c2_6
        #   So (tgt6[2] ^ w_c2) = rm1_p5 ^ s6 ^ b[1] = (1^s2 ^ s3*s4^s3*s5^s4*s5) ^ s6 ^ (1^s1)
        #   Notice s_top = s6 ^ s7!! So s_top * (tgt6[2] ^ w_c2) ALREADY HAS (s6^s7)*(s3*s4^s3*s5^s4*s5)!!
        s_top_j6 = s[6] ^ s[7]
        rm1_xor_wc2 = rm1_p5 ^ s[6] ^ b[1]

        # j=7 (framed by 1^s7):
        f7 = 1 ^ s[7]
        cin7_m6 = s[7] if cm == "s" else (1 ^ s[7])
        rm6_f7 = 0 ^ f7
        rm6_p7 = (rm6_f7 ^ b[5] ^ cin7_m6) ^ f7
        c0_7 = maj(rm6_f7, b[5], cin7_m6)
        rm5_f7 = (s[5] ^ s[6]) ^ f7
        rm5_p7 = (rm5_f7 ^ b[4] ^ c0_7) ^ f7
        c1_7 = maj(rm5_f7, b[4], c0_7)
        rm4_f7 = (s[4] ^ s[6]) ^ f7
        c2_7 = maj(rm4_f7, b[3], c1_7)

        # Check residual of c2_7 ^ (s_top_j6 & rm1_xor_wc2) in terms of (s1..s7)!
        # WAIT: for cm='1ms', check what s_top_j6 * rm1_xor_wc2 gives vs c2_7!
        # For cm='1ms', c2_7 cubic is ['s3*s4*s5', 's3*s4*s6', 's4*s5*s6', 's3*s5*s7', 's3*s6*s7', 's5*s6*s7']
        # Wait: let's check both cm='s' and cm='1ms'!
        c2_7_rem = c2_7 ^ (s_top_j6 & rm1_xor_wc2)

        # j=8 (framed by 1^s8):
        f8 = 1 ^ s[8]
        rm6_f8 = rm6_p7 ^ f8
        c1_8 = maj(rm6_f8, b[4], b[5])
        rm5_f8 = rm5_p7 ^ f8
        c2_8 = maj(rm5_f8, b[3], c1_8)

        if cm == "s":
            ccz8 = (s[4] ^ s[5]) & (s[7] ^ s[8]) & (s[3] ^ s[4] ^ s[6] ^ s[7])
        else:
            ccz8 = (s[4] ^ s[5]) & (s[7] ^ s[8]) & (s[3] ^ s[6])
        c2_8_rem = c2_8 ^ ccz8

        tt_c1_7.append(c1_7); tt_c2_7.append(c2_7); tt_c2_7_rem.append(c2_7_rem)
        tt_c1_8.append(c1_8); tt_c2_8.append(c2_8); tt_c2_8_rem.append(c2_8_rem)

    for lbl, tt in [("c2_7_rem (after s_top*(tgt2^wc2))", tt_c2_7_rem), ("c2_8_rem (after 1-CCZ)", tt_c2_8_rem)]:
        terms = anf_from_tt(tt, names)
        max_deg = max((0 if x == "1" else x.count("*") + 1 for x in terms), default=0)
        print(f"  {lbl:36s}: max_deg={max_deg}, {len(terms):2d} terms -> {terms}")
