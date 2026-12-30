# SPDX-License-Identifier: Apache-2.0
"""Test adding a tiny cubic/top-bit correction (e.g. c*(b_top & b_{top-1})) to bipolar RECOVER & LIFT!
Checks BOTH:
  - L=7 (j61_L7_h5_4q2and_Hge0_cap60): A7_new (lbits=1,2) AND A6_new (lbits=2,3,4) AND BOTH-SIDES A6!
  - L=6 (j61_L6_h6_4q2and_Hge0_cap60 & p0.npy): A8_new (lbits=1,2) AND A7_new (lbits=2,3)!
Also tests EXACT compressor + Tape cost of L=7 BOTH-SIDES A6 (m32=1, m16=0, rem256=96)!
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


def search_l7_cubic_rec(H7, p7, label):
    T = p7 >> 7; L = p7 & 127
    h = H7[T + 4096]; C = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + C
    s = (T < 0).astype(np.int64)
    Mn = np.where(T_new < 0, ~T_new, T_new)
    A7n = Mn >> 5
    av7 = np.arange(128, dtype=np.int64); b7 = [(av7 >> i) & 1 for i in range(7)]
    # Exact (A7^2 + A7)/4 = 32*A7 - sum_{j<k} (b_j^b_k)*2^(j+k-2)
    # Try dropping EVEN MORE columns (w32 AND w16!) when we add cubic terms!
    D_base = ((b7[5]^b7[6])<<9) + ((b7[4]^b7[6])<<8) + (((b7[3]^b7[6])+(b7[4]^b7[5]))<<7) + (((b7[2]^b7[6])+(b7[3]^b7[5]))<<6)
    w32_7 = [(b7[1]^b7[6], "1^6"), (b7[2]^b7[5], "2^5"), (b7[3]^b7[4], "3^4")]
    w16_7 = [(b7[0]^b7[6], "0^6"), (b7[1]^b7[5], "1^5"), (b7[2]^b7[4], "2^4")]

    p65 = b7[6] & b7[5]
    p64 = b7[6] & b7[4]
    # Correction library (name, fn(sv), extra_ands, extra_cols, const_off):
    # Note: -W*x = W*(~x) - W!
    corrs = [
        ("none",               lambda sv: 0*b7[6],                                      0, {}, 0),
        ("+32*s",              lambda sv: 32*sv,                                        0, {5: 1}, 0),
        ("+64*s",              lambda sv: 64*sv,                                        0, {6: 1}, 0),
        ("+32*s-32*p65",       lambda sv: 32*sv - 32*p65,                               1, {5: 2}, -32),
        ("+32*s-64*p65",       lambda sv: 32*sv - 64*p65,                               1, {5: 1, 6: 1}, -64),
        ("+64*s-64*p65",       lambda sv: 64*sv - 64*p65,                               1, {6: 2}, -64),
        ("+32*s-96*p65",       lambda sv: 32*sv - 96*p65,                               1, {5: 2, 6: 1}, -96),
        ("+64*s-96*p65",       lambda sv: 64*sv - 96*p65,                               1, {5: 1, 6: 2}, -96),
        ("+32*s-128*p65",      lambda sv: 32*sv - 128*p65,                              1, {5: 1, 7: 1}, -128),
        ("+64*s-128*p65",      lambda sv: 64*sv - 128*p65,                              1, {6: 1, 7: 1}, -128),
        ("+64*s-64*p65-32*p64",lambda sv: 64*sv - 64*p65 - 32*p64,                      2, {5: 1, 6: 2}, -96),
        ("+32*s-64*p65-32*p64",lambda sv: 32*sv - 64*p65 - 32*p64,                      2, {5: 2, 6: 1}, -96),
        ("+64*s-64*p65-64*p64",lambda sv: 64*sv - 64*p65 - 64*p64,                      2, {6: 3}, -128),
        ("-64*p65",            lambda sv: -64*p65,                                      1, {6: 1}, -64),
        ("-96*p65",            lambda sv: -96*p65,                                      1, {5: 1, 6: 1}, -96),
        ("+32*s+32*b6-64*p65", lambda sv: 32*sv + 32*b7[6] - 64*p65,                    1, {5: 2, 6: 1}, -64),
        ("+64*s+32*b6-64*p65", lambda sv: 64*sv + 32*b7[6] - 64*p65,                    1, {5: 1, 6: 2}, -64),
        ("+64*s+64*b6-128*p65",lambda sv: 64*sv + 64*b7[6] - 128*p65,                   1, {6: 2, 7: 1}, -128),
        # Also test +64*s + 64*(b6&~b5) = 64*s + 64*b6 - 64*p65!
        ("+64*s+64*(b6&~b5)",  lambda sv: 64*sv + 64*(b7[6] & (1 - b7[5])),             1, {6: 2}, 0),
        ("+32*s+64*(b6&~b5)",  lambda sv: 32*sv + 64*(b7[6] & (1 - b7[5])),             1, {5: 1, 6: 1}, 0),
        ("+64*s+32*(b6&~b5)",  lambda sv: 64*sv + 32*(b7[6] & (1 - b7[5])),             1, {5: 1, 6: 1}, 0),
        ("+32*s+32*(b6&~b5)",  lambda sv: 32*sv + 32*(b7[6] & (1 - b7[5])),             1, {5: 2}, 0),
        # Notice: (2s-1)*32*b6 = 32*(s^~b6) + 32*s - 32*b6? No, 32*(b6^~s) + 32*s - 32 = 32*b6 if s=1, -32*b6 if s=0!
        # Wait: what about linear -32*b6 (0 ANDs!!)?!
        ("+32*s-32*b6",        lambda sv: 32*sv - 32*b7[6],                             0, {5: 2}, -32),
        ("+64*s-32*b6",        lambda sv: 64*sv - 32*b7[6],                             0, {5: 1, 6: 1}, -32),
        ("+32*s-64*b6",        lambda sv: 32*sv - 64*b7[6],                             0, {5: 1, 6: 1}, -64),
        ("+64*s-64*b6",        lambda sv: 64*sv - 64*b7[6],                             0, {6: 2}, -64),
        ("+32*s-32*b6-32*b5",  lambda sv: 32*sv - 32*b7[6] - 32*b7[5],                  0, {5: 3}, -64),
        ("+64*s-32*b6-32*b5",  lambda sv: 64*sv - 32*b7[6] - 32*b7[5],                  0, {5: 2, 6: 1}, -64),
        ("+64*s-64*b6-32*b5",  lambda sv: 64*sv - 64*b7[6] - 32*b7[5],                  0, {5: 1, 6: 2}, -96),
        ("+32*s+32*b6",        lambda sv: 32*sv + 32*b7[6],                             0, {5: 2}, 0),
        ("+64*s+32*b6",        lambda sv: 64*sv + 32*b7[6],                             0, {5: 1, 6: 1}, 0),
        ("+64*s-32*b5",        lambda sv: 64*sv - 32*b7[5],                             0, {5: 1, 6: 1}, -32),
        ("+32*s-32*b5",        lambda sv: 32*sv - 32*b7[5],                             0, {5: 2}, -32),
        # What about +32*b6 - 32*p65 = +32*(b6&~b5)? Already above! What about -128*b6 + ...?
        ("+64*s-64*p65-32*b6", lambda sv: 64*sv - 64*p65 - 32*b7[6],                    1, {5: 1, 6: 2}, -96),
        ("+64*s-64*p65+32*b5", lambda sv: 64*sv - 64*p65 + 32*b7[5],                    1, {5: 1, 6: 2}, -64),
        # Wait: what about linear in A7 (-16*A7 or -32*A7)? In our 32*A7 base:
        # 32*A7 - 32*(b6*64) = ... no, A7*16 = 16*b0 + 32*b1 + 64*b2 + 128*b3 + ...
        # Wait: -C*H'(T) in units of 128*C is -128 * (C^2 / 128) ~ -C^2 ~ -(A7/32)^4 / ...!
        # Let's check exact magnitude of H(T_new) - H(T_old) at max T!
        # At T=4064, C=32, H'(T) ~ 2*T/4096 = 2 -> H(T_new) - H(T_old) ~ 2*32 = 64 -> in 128*C units, that's 64!
        # WAIT: 64 is SMALL! At A7=127, 64*p65 is 64!! And at A7=64, C=8, H'=1 -> 8!
        # So H(T_new - C) - H(T_new) = -64 * (A7/128)^3!!
        # That's why -64*p65 (or -32*p65 - 32*b6*b5*b4) should nail it!
        ("+64*s-64*(b6&b5&b4)",lambda sv: 64*sv - 64*(b7[6]&b7[5]&b7[4]),               2, {6: 2}, -64),
        ("+32*s-64*(b6&b5&b4)",lambda sv: 32*sv - 64*(b7[6]&b7[5]&b7[4]),               2, {5: 1, 6: 1}, -64),
        ("+32*s-32*p65-32*(b6&b5&b4)", lambda sv: 32*sv - 32*p65 - 32*(b7[6]&b7[5]&b7[4]), 2, {5: 3}, -64),
        ("+64*s-32*p65-32*(b6&b5&b4)", lambda sv: 64*sv - 32*p65 - 32*(b7[6]&b7[5]&b7[4]), 2, {5: 2, 6: 1}, -64),
        # Also test +64*s + 64*(b6&b5) (positive sign in case H(T_old) > H(T_new) for s=1?!)
        # WAIT A SECOND!! FOR s = 1 (T < 0), T_new = T + C has SMALLER MAGNITUDE |T_new| = |T_old| - C!!
        # SO FOR s = 0: H(T_old) = H(T_new) - 64*(A7/128)^3  (NEGATIVE!!)
        # AND FOR s = 1: H(T_old) = H(T_new) + 64*(A7/128)^3 (POSITIVE!!)
        # OH!! MY!! GOD!! IT HAS SIGN (2*s - 1)!!
        # (2*s - 1) * 64 * p65 = 64*(p65 ^ ~s) + 64*s - 64!!  [ONLY 1 AND GATE (p65) + 0-AND BIPOLAR XOR WITH ~s!!]
        ("(2s-1)*64*p65",          lambda sv: (2*sv - 1)*64*p65,                        1, {6: 2}, -64),
        ("(2s-1)*32*p65",          lambda sv: (2*sv - 1)*32*p65,                        1, {5: 2}, -32),
        ("(2s-1)*64*p65+32*s",     lambda sv: (2*sv - 1)*64*p65 + 32*sv,                1, {5: 1, 6: 2}, -64),
        ("(2s-1)*32*p65+32*s",     lambda sv: (2*sv - 1)*32*p65 + 32*sv,                1, {5: 3}, -32),
        ("(2s-1)*32*p65+64*s",     lambda sv: (2*sv - 1)*32*p65 + 64*sv,                1, {5: 2, 6: 1}, -32),
        ("(2s-1)*64*b6",           lambda sv: (2*sv - 1)*64*b7[6],                      0, {6: 2}, -64),
        ("(2s-1)*32*b6",           lambda sv: (2*sv - 1)*32*b7[6],                      0, {5: 2}, -32),
        ("(2s-1)*32*b6+32*s",      lambda sv: (2*sv - 1)*32*b7[6] + 32*sv,              0, {5: 3}, -32),
        ("(2s-1)*32*(b6+b5)",      lambda sv: (2*sv - 1)*32*(b7[6] + b7[5]),            0, {5: 4}, -64),
        ("(2s-1)*(32*b6+16*b5)",   lambda sv: (2*sv - 1)*(32*b7[6] + 16*b7[5]),         0, {4: 2, 5: 2}, -48),
        ("(2s-1)*(64*b6+32*b5)",   lambda sv: (2*sv - 1)*(64*b7[6] + 32*b7[5]),         0, {5: 2, 6: 2}, -96),
        ("(2s-1)*(32*b6+32*p65)",  lambda sv: (2*sv - 1)*(32*b7[6] + 32*p65),           1, {5: 4}, -64),
        ("(2s-1)*(64*p65+32*p64)", lambda sv: (2*sv - 1)*(64*p65 + 32*p64),             2, {5: 2, 6: 2}, -96),
    ]

    print(f"\n=== L=7 [{label}] CUBIC/SIGNED BIPOLAR REVERSE A7_new SEARCH ===")
    hits = []
    for lbits in (1, 2):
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
        for m32 in range(8):
            n32 = m32.bit_count()
            d32 = sum(w32_7[i][0] << 5 for i in range(3) if (m32 >> i) & 1)
            for m16 in (0, 1, 2, 3, 4, 5, 6, 7):
                if n32 < 3 and m16 > 0:
                    continue  # skip weird mixes if we want fast
                n16 = m16.bit_count()
                d16 = sum(w16_7[i][0] << 4 for i in range(3) if (m16 >> i) & 1)
                D = D_base + d32 + d16
                comp_wt = (512 + 256 + 256 + 128) + 32*n32 + 16*n16 + mask_L
                for cname, cfn, ca, cc, coff in corrs:
                    for bias in range(-128, 129, 16):
                        bad = 0
                        for sv in (0, 1):
                            ha = 32 * av7 - D + cfn(sv) + bias
                            bad += int(np.sum(act[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                        if bad == 0:
                            const_tot = bias - comp_wt + coff
                            rem256 = const_tot % 256
                            cb = {4: n16 + l_cols.get(4, 0) + cc.get(4, 0),
                                  5: 1 + n32 + l_cols.get(5, 0) + cc.get(5, 0),
                                  6: 1 + 2 + l_cols.get(6, 0) + cc.get(6, 0),
                                  7: 1 + 2 + 1 + cc.get(7, 0),
                                  8: 2, 9: 2, 10: 1, 11: 1}
                            min_c = 4 if (cb[4] > 0 or (rem256 & 16)) else 5
                            ac256, cout = exact_compressor_cost(cb, rem256, min_c, 7)
                            aall, _ = exact_compressor_cost(cb, rem256, min_c, 11)
                            hits.append((ac256 + ca, aall + ca, cout, lbits, m32, m16, cname, bias, const_tot, rem256))
                            break
    hits.sort()
    print("  TOP 12 (c256+ca, all+ca, cout, lbits, m32, m16, cname, bias, const, rem256):")
    for x in hits[:12]:
        print("   ", x)


def search_l6_cubic_rec(H6, p6, label):
    T = p6 >> 6; L = p6 & 63
    h = H6[T + 8192]; q = (L + h) >> 6; L_out = (L + h) & 63; T_new = T + q
    s = (T < 0).astype(np.int64)
    Mn = np.where(T_new < 0, ~T_new, T_new)
    A8n = Mn >> 5
    av8 = np.arange(256, dtype=np.int64); b8 = [(av8 >> i) & 1 for i in range(8)]
    D_base = np.zeros(256, dtype=np.int64)
    for j in range(8):
        for k in range(j + 1, 8):
            if j + k >= 9:
                D_base += (b8[j] ^ b8[k]) << (j + k - 4)
    w16_8 = [(b8[1]^b8[7], "1^7"), (b8[2]^b8[6], "2^6"), (b8[3]^b8[5], "3^5")]
    w8_8  = [(b8[0]^b8[7], "0^7"), (b8[1]^b8[6], "1^6"), (b8[2]^b8[5], "2^5"), (b8[3]^b8[4], "3^4")]
    p76 = b8[7] & b8[6]
    p75 = b8[7] & b8[5]
    # Note: for L=6, 64*q + L_out ~ H(T_new - q) ~ H(T_new) + (2s-1)*q*H'(T_new)!
    # At max T=8128, q=64, H'~1 -> H(T_old) - H(T_new) ~ (2s-1)*64!
    corrs = [
        ("(2s-1)*64*p76",          lambda sv: (2*sv - 1)*64*p76,                        1, {6: 2}, -64),
        ("(2s-1)*32*p76",          lambda sv: (2*sv - 1)*32*p76,                        1, {5: 2}, -32),
        ("(2s-1)*48*p76",          lambda sv: (2*sv - 1)*48*p76,                        1, {4: 2, 5: 2}, -48),
        ("(2s-1)*32*p76+16*s",     lambda sv: (2*sv - 1)*32*p76 + 16*sv,                1, {4: 1, 5: 2}, -32),
        ("(2s-1)*32*p76+32*s",     lambda sv: (2*sv - 1)*32*p76 + 32*sv,                1, {5: 3}, -32),
        ("(2s-1)*64*p76+16*s",     lambda sv: (2*sv - 1)*64*p76 + 16*sv,                1, {4: 1, 6: 2}, -64),
        ("(2s-1)*32*b7",           lambda sv: (2*sv - 1)*32*b8[7],                      0, {5: 2}, -32),
        ("(2s-1)*48*b7",           lambda sv: (2*sv - 1)*48*b8[7],                      0, {4: 2, 5: 2}, -48),
        ("(2s-1)*(32*b7+16*b6)",   lambda sv: (2*sv - 1)*(32*b8[7] + 16*b8[6]),         0, {4: 2, 5: 2}, -48),
        ("(2s-1)*(32*p76+16*p75)", lambda sv: (2*sv - 1)*(32*p76 + 16*p75),             2, {4: 2, 5: 2}, -48),
        ("(2s-1)*(32*p76+16*b7)",  lambda sv: (2*sv - 1)*(32*p76 + 16*b8[7]),           1, {4: 2, 5: 2}, -48),
        ("(2s-1)*(16*b7+8*b6)",    lambda sv: (2*sv - 1)*(16*b8[7] + 8*b8[6]),          0, {3: 2, 4: 2}, -24),
        ("(2s-1)*(32*b7+16*p76)",  lambda sv: (2*sv - 1)*(32*b8[7] + 16*p76),           1, {4: 2, 5: 2}, -48),
        ("(2s-1)*32*(b7&b6&b5)",   lambda sv: (2*sv - 1)*32*(b8[7]&b8[6]&b8[5]),        2, {5: 2}, -32),
        ("(2s-1)*64*(b7&b6&b5)",   lambda sv: (2*sv - 1)*64*(b8[7]&b8[6]&b8[5]),        2, {6: 2}, -64),
        ("(2s-1)*(32*p76+32*(b7&b6&b5))", lambda sv: (2*sv-1)*(32*p76+32*(b8[7]&b8[6]&b8[5])), 2, {5: 4}, -64),
    ]
    print(f"\n=== L=6 [{label}] CUBIC/SIGNED BIPOLAR REVERSE A8_new SEARCH ===")
    hits = []
    for lbits in (1, 2):
        mask_L = ((1 << lbits) - 1) << (6 - lbits)
        val = 64 * q + (L_out & mask_L)
        lo_r = np.full((2, 256), -10**9); hi_r = np.full((2, 256), 10**9)
        act = np.zeros((2, 256), dtype=bool)
        for sv in (0, 1):
            for av in range(256):
                m = (s == sv) & (A8n == av)
                if np.any(m):
                    act[sv, av] = True
                    lo_r[sv, av] = int(val[m].max()) - 64
                    hi_r[sv, av] = int(val[m].min()) + 63
        l_cols = {i: 1 for i in range(6 - lbits, 6)}
        for m16 in range(8):
            n16 = m16.bit_count()
            d16 = sum(w16_8[i][0] << 4 for i in range(3) if (m16 >> i) & 1)
            for m8 in (0, 15) if n16 == 3 else (0,):
                n8 = m8.bit_count()
                d8 = sum(w8_8[i][0] << 3 for i in range(4) if (m8 >> i) & 1)
                D = D_base + d16 + d8
                comp_wt = (1296 - 48) + 16*n16 + 8*n8 + mask_L
                for cname, cfn, ca, cc, coff in corrs:
                    for bias in range(-64, 65, 8):
                        bad = 0
                        for sv in (0, 1):
                            ha = 16 * av8 - D + cfn(sv) + bias
                            bad += int(np.sum(act[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                        if bad == 0:
                            const_tot = bias - comp_wt + coff
                            rem128 = const_tot % 128
                            cb = {3: n8 + l_cols.get(3, 0) + cc.get(3, 0),
                                  4: 1 + n16 + l_cols.get(4, 0) + cc.get(4, 0),
                                  5: 1 + 3 + l_cols.get(5, 0) + cc.get(5, 0),
                                  6: 1 + 2 + 1 + cc.get(6, 0),
                                  7: 1 + 2, 8: 2, 9: 2, 10: 1, 11: 1}
                            min_c = 3 if (cb[3] > 0 or (rem128 & 8)) else 4
                            ac128, cout = exact_compressor_cost(cb, rem128, min_c, 6)
                            aall, _ = exact_compressor_cost(cb, rem128, min_c, 11)
                            hits.append((ac128 + ca, aall + ca, cout, lbits, m16, m8, cname, bias, const_tot, rem128))
                            break
    hits.sort()
    print("  TOP 12 (c128+ca, all+ca, cout, lbits, m16, m8, cname, bias, const, rem128):")
    for x in hits[:12]:
        print("   ", x)


def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H_l7 = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    search_l7_cubic_rec(H_l7, p7, "j61_L7_h5_4q2and_Hge0_cap60")

    H_l6 = np.load(CURVE / "H_j61_L6_h6_4q2and_Hge0_cap60.npy")
    search_l6_cubic_rec(H_l6, p7, "j61_L6_h6_4q2and_Hge0_cap60")

    _, sq, c3 = formula(0)
    H_p0 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db_p0 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p_p0 = np.unique(db_p0["p"].astype(np.int64))
    search_l6_cubic_rec(H_p0, p_p0, "council58 p0.npy")

if __name__ == "__main__":
    main()
