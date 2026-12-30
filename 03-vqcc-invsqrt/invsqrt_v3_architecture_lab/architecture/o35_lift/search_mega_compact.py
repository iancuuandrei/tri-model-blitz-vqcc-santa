# SPDX-License-Identifier: Apache-2.0
"""Mega search for ultra-compact X_rec and LIFT formulas on BOTH L=7 (H7 & H7+1) and L=6 (p0.npy),
testing +64*s, +64*(s&b_top), dropping low columns completely (n_low=0!), and exact column counts."""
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
from verify_full_domain_taps import build_table, load_front_db

def exact_compressor_cost(col_bits, const_rem, min_col, max_col):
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

def search_l7():
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
    f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
    H7 = f_even7 >> 1
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T = p7 >> 7; L = p7 & 127

    for hname, H_use in [("H7_pos (H7+1)", H7 + 1), ("H7_exact", H7)]:
        h = H_use[T + 4096]; q = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + q
        s = (T < 0).astype(np.int64)
        M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
        print(f"\n==================== L=7 [{hname}] ====================")

        # --- 1. FORWARD LIFT on (s, A5 = M>>7) ---
        A5 = M >> 7
        glo = np.full((2, 32), -999); ghi = np.full((2, 32), 999)
        for sv in (0, 1):
            for av in range(32):
                m = (s == sv) & (A5 == av)
                if np.any(m):
                    glo[sv, av] = q[m].max() - 3; ghi[sv, av] = q[m].min()
        av5 = np.arange(32, dtype=np.int64); b5 = [(av5 >> i) & 1 for i in range(5)]
        D5_hi = ((b5[3]^b5[4])<<7) + ((b5[2]^b5[4])<<6) + (((b5[1]^b5[4])+(b5[2]^b5[3]))<<5)
        w16 = [(b5[0]^b5[4], "0^4"), (b5[1]^b5[3], "1^3")]
        w8  = [(b5[0]^b5[3], "0^3"), (b5[1]^b5[2], "1^2")]
        s_opts5 = [
            ("0",              lambda sv: 0*b5[4],           0, {}, 0),
            ("-16*s",          lambda sv: -16*sv,            0, {4: 1}, -16),
            ("-32*s",          lambda sv: -32*sv,            0, {5: 1}, -32),
            ("-8*s",           lambda sv: -8*sv,             0, {3: 1}, -8),
            ("-24*s",          lambda sv: -24*sv,            0, {3: 1, 4: 1}, -24),
            ("+16*s",          lambda sv: 16*sv,             0, {4: 1}, 0),
            ("+32*s",          lambda sv: 32*sv,             0, {5: 1}, 0),
            ("-32*(s&b4)",     lambda sv: -32*(sv & b5[4]),  1, {5: 1}, -32),
            ("-32*(s&b4)+16*b4", lambda sv: -32*(sv & b5[4]) + 16*b5[4], 1, {4: 1, 5: 1}, -32),
            ("-16*(s&b4)",     lambda sv: -16*(sv & b5[4]),  1, {4: 1}, -16),
        ]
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
                            cb = {3: n8 + cc.get(3, 0), 4: n16 + cc.get(4, 0), 5: 1 + 2 + cc.get(5, 0) + 1, 6: 1 + 1 + 1, 7: 1 + 1, 8: 1, 9: 1}
                            min_c = 3 if (cb[3] > 0 or (rem128 & 8)) else (4 if (cb[4] > 0 or (rem128 & 16)) else 5)
                            ac128, cout = exact_compressor_cost(cb, rem128, min_c, 6)
                            aqhi, _ = exact_compressor_cost(cb, rem128, min_c, 9)
                            hits_f.append((aqhi + ca, ac128 + ca, cout, m16, m8, sname, c0_v, const_tot, rem128))
                            break
        hits_f.sort()
        print(f"  L=7 FORWARD LIFT top 6 (qhi_ANDs, c128_ANDs, cout128, m16, m8, sname, c0, const, rem128):")
        for x in hits_f[:6]:
            print("   ", x)

        # --- 2. REVERSE RECOVER on A7_new = Mn >> 5 ---
        A7n = Mn >> 5
        av7 = np.arange(128, dtype=np.int64); b7 = [(av7 >> i) & 1 for i in range(7)]
        # Exact: (A7^2 + A7)/4 = 32*A7 - sum_{0<=j<k<=6} (b_j^b_k)*2^(j+k-2)
        # Note weights of j+k: 11->512, 10->256, 9->128 (2), 8->64 (2), 7->32 (3), 6->16 (3), 5->8 (3)
        D_hi7 = np.zeros(128, dtype=np.int64)
        for j in range(7):
            for k in range(j + 1, 7):
                if j + k >= 7:
                    D_hi7 += (b7[j] ^ b7[k]) << (j + k - 2)
        w16_7 = [(b7[0]^b7[6], "0^6"), (b7[1]^b7[5], "1^5"), (b7[2]^b7[4], "2^4")]
        s_opts7 = [
            ("0",                 lambda sv: 0*b7[6],                           0, {}, 0),
            ("+32*s",             lambda sv: 32*sv,                             0, {5: 1}, 0),
            ("+48*s",             lambda sv: 48*sv,                             0, {4: 1, 5: 1}, 0),
            ("+64*s",             lambda sv: 64*sv,                             0, {6: 1}, 0),
            ("+80*s",             lambda sv: 80*sv,                             0, {4: 1, 6: 1}, 0),
            ("+96*s",             lambda sv: 96*sv,                             0, {5: 1, 6: 1}, 0),
            ("+128*s",            lambda sv: 128*sv,                            0, {7: 1}, 0),
            ("+64*(s&b6)",        lambda sv: 64*(sv & b7[6]),                   1, {6: 1}, 0),
            ("+64*(s&b6)-32*b6",  lambda sv: 64*(sv & b7[6]) - 32*b7[6],        1, {5: 1, 6: 1}, -32),
            ("+64*(s&b6)-64*b6",  lambda sv: 64*(sv & b7[6]) - 64*b7[6],        1, {6: 2}, -64),
            ("+32*(s&b6)+32*s",   lambda sv: 32*(sv & b7[6]) + 32*sv,           1, {5: 2}, 0),
            ("+64*(s&b6)+32*s",   lambda sv: 64*(sv & b7[6]) + 32*sv,           1, {5: 1, 6: 1}, 0),
            ("(2s-1)*32*b6",      lambda sv: (2*sv - 1)*32*b7[6],               0, {5: 2}, -32),
            ("(2s-1)*64*b6",      lambda sv: (2*sv - 1)*64*b7[6],               0, {6: 2}, -64),
        ]
        hits_r = []
        for lbits in (1, 2, 3):
            mask_L = ((1 << lbits) - 1) << (7 - lbits)
            val = 128 * q + (L_out & mask_L)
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
                            cb = {
                                4: n16 + l_cols.get(4, 0) + cc.get(4, 0),
                                5: 1 + 3 + l_cols.get(5, 0) + cc.get(5, 0),
                                6: 1 + 2 + l_cols.get(6, 0) + cc.get(6, 0),
                                7: 1 + 2 + 1 + cc.get(7, 0),
                                8: 1 + 1, 9: 1 + 1, 10: 1, 11: 1,
                            }
                            min_c = 4 if (cb[4] > 0 or (rem256 & 16)) else 5
                            ac256, cout = exact_compressor_cost(cb, rem256, min_c, 7)
                            aall, _ = exact_compressor_cost(cb, rem256, min_c, 11)
                            hits_r.append((aall + ca, ac256 + ca, cout, lbits, m16, sname, bias, const_tot, rem256))
                            break
        hits_r.sort()
        print(f"  L=7 REVERSE RECOVER top 10 (all_ANDs, c256_ANDs, cout256, lbits, m16, sname, bias, const, rem256):")
        for x in hits_r[:10]:
            print("   ", x)

def search_l6():
    t_all, sq, c3 = formula(0)
    H = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p = np.unique(db["p"].astype(np.int64))
    T = p >> 6; L = p & 63
    h = H[T + 8192]; q = (L + h) >> 6; L_out = (L + h) & 63; T_new = T + q
    s = (T < 0).astype(np.int64)
    Mn = np.where(T_new < 0, ~T_new, T_new)
    A8n = Mn >> 5
    av8 = np.arange(256, dtype=np.int64); b8 = [(av8 >> i) & 1 for i in range(8)]
    D_hi8 = np.zeros(256, dtype=np.int64)
    for j in range(8):
        for k in range(j + 1, 8):
            if j + k >= 8:
                D_hi8 += (b8[j] ^ b8[k]) << (j + k - 4)
    w8 = [(b8[0]^b8[7], "0^7"), (b8[1]^b8[6], "1^6"), (b8[2]^b8[5], "2^5"), (b8[3]^b8[4], "3^4")]
    s_opts8 = [
        ("+32*s",               lambda sv: 32*sv,                           0, {5: 1}, 0),
        ("+48*s",               lambda sv: 48*sv,                           0, {4: 1, 5: 1}, 0),
        ("+64*s",               lambda sv: 64*sv,                           0, {6: 1}, 0),
        ("+32*(s&b7)+16*s",     lambda sv: 32*(sv & b8[7]) + 16*sv,         1, {4: 1, 5: 1}, 0),
        ("+64*(s&b7)-32*b7",    lambda sv: 64*(sv & b8[7]) - 32*b8[7],      1, {5: 1, 6: 1}, -32),
        ("+64*(s&b7)-16*b7",    lambda sv: 64*(sv & b8[7]) - 16*b8[7],      1, {4: 1, 6: 1}, -16),
        ("+32*(s&b7)-16*b7",    lambda sv: 32*(sv & b8[7]) - 16*b8[7],      1, {4: 1, 5: 1}, -16),
        ("+32*(s&b7)+32*(s&b7&b6)-32*b7", lambda sv: 32*(sv&b8[7]) + 32*(sv&b8[7]&b8[6]) - 32*b8[7], 2, {5: 3}, -32),
        ("(2s-1)*32*b7",        lambda sv: (2*sv - 1)*32*b8[7],             0, {5: 2}, -32),
        ("(2s-1)*32*(b7&b6)",   lambda sv: (2*sv - 1)*32*(b8[7]&b8[6]),     1, {5: 2}, -32),
        ("(2s-1)*(16b7+8b6)",   lambda sv: (2*sv - 1)*(16*b8[7]+8*b8[6]),   0, {3: 2, 4: 2}, -24),
        ("+64*(s&b7&b6)-32*(b7&b6)", lambda sv: 64*(sv&b8[7]&b8[6]) - 32*(b8[7]&b8[6]), 2, {5: 1, 6: 1}, -32),
        ("+48*(s&b7&b6)-24*(b7&b6)", lambda sv: 48*(sv&b8[7]&b8[6]) - 24*(b8[7]&b8[6]), 2, {3: 1, 4: 2, 5: 1}, -24),
    ]
    print("\n==================== L=6 [p0.npy] MEGA RECOVER SEARCH ====================")
    hits = []
    for lbits in (1, 2, 3):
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
        for m8 in range(16):
            n8 = m8.bit_count()
            D = D_hi8 + sum(w8[i][0] << 3 for i in range(4) if (m8 >> i) & 1)
            comp_wt = 1296 + 8 * n8 + mask_L
            for sname, sfn, ca, cc, coff in s_opts8:
                for bias in range(-64, 65, 8):
                    bad = 0
                    for sv in (0, 1):
                        ha = 16 * av8 - D + sfn(sv) + bias
                        bad += int(np.sum(act[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                    if bad == 0:
                        const_tot = bias - comp_wt + coff
                        rem128 = const_tot % 128
                        cb = {
                            3: n8 + l_cols.get(3, 0) + cc.get(3, 0),
                            4: 1 + 3 + l_cols.get(4, 0) + cc.get(4, 0),
                            5: 1 + 3 + l_cols.get(5, 0) + cc.get(5, 0),
                            6: 1 + 2 + 1 + cc.get(6, 0),
                            7: 1 + 2, 8: 1 + 1, 9: 1 + 1, 10: 1, 11: 1,
                        }
                        min_c = 3 if (cb[3] > 0 or (rem128 & 8)) else 4
                        ac128, cout = exact_compressor_cost(cb, rem128, min_c, 6)
                        aall, _ = exact_compressor_cost(cb, rem128, min_c, 11)
                        hits.append((aall + ca, ac128 + ca, cout, lbits, m8, sname, bias, const_tot, rem128))
                        break
    hits.sort()
    print(f"  L=6 REVERSE RECOVER top 10 (all_ANDs, c128_ANDs, cout128, lbits, m8, sname, bias, const, rem128):")
    for x in hits[:10]:
        print("   ", x)

if __name__ == "__main__":
    search_l7()
    search_l6()
