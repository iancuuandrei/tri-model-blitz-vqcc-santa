# SPDX-License-Identifier: Apache-2.0
"""Test the HUGE breakthrough:
  - L=7 RECOVER on A6_new = Mn >> 6 (ONLY 6 BITS!!) + L_top(4b) + s + c0  (target: ~9/14 ANDs!)
  - L=6 RECOVER on A7_new = Mn >> 6 (ONLY 7 BITS!!) + L_top(4b) + s + c0  (target: ~13/19 ANDs!)
  - Also test L=7 7+3 and L=6 6+3 exact minimal circuits!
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

def test_l7_a6():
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
        Mn = np.where(T_new < 0, ~T_new, T_new)
        A6n = Mn >> 6  # ONLY 6 BITS!!
        av6 = np.arange(64, dtype=np.int64); b6 = [(av6 >> i) & 1 for i in range(6)]
        # Exact: A6^2 + A6 = 64*A6 - sum_{0<=j<k<=5} (b_j^b_k) * 2^(j+k)
        # Note weights: j+k=9(512), 8(256), 7(128, x2), 6(64, x2), 5(32, x3), 4(16, x2), 3(8, x2), 2(4, x1), 1(2, x1)
        D_hi = np.zeros(64, dtype=np.int64)
        for j in range(6):
            for k in range(j + 1, 6):
                if j + k >= 5:  # wt >= 32 (9 XORs!)
                    D_hi += (b6[j] ^ b6[k]) << (j + k)
        w16 = [(b6[0]^b6[4], "0^4"), (b6[1]^b6[3], "1^3")]
        w8  = [(b6[0]^b6[3], "0^3"), (b6[1]^b6[2], "1^2")]
        # Exact cubic/shift term for L=7 on A6n:
        # At M=4096 (A6=64): H(T_new - q) - H(T_new) = (2s-1)*q*dH/dM = (2s-1)*32*2 = (2s-1)*64!
        # Plus cubic (1-2s)*30 => NET = (2s-1) * 34 * (A6/64)^3!
        # Wait: ALSO linear shift from midpoint: M_new = 64*A6 + 31.5 -> M_new^2/4096 = A6^2 + 0.984*A6 + 0.24!
        # So H_eff(s, A6) = 64*A6 - D_full + (2s-1)*34*(A6/64)^3!
        s_opts = [
            ("0",                        lambda sv: 0*b6[5],                           0, {}, 0),
            ("+32*s",                    lambda sv: 32*sv,                             0, {5: 1}, 0),
            ("+48*s",                    lambda sv: 48*sv,                             0, {4: 1, 5: 1}, 0),
            ("+64*s",                    lambda sv: 64*sv,                             0, {6: 1}, 0),
            ("(2s-1)*16*b5",             lambda sv: (2*sv - 1)*16*b6[5],               0, {4: 2}, -16),
            ("(2s-1)*32*b5",             lambda sv: (2*sv - 1)*32*b6[5],               0, {5: 2}, -32),
            ("(2s-1)*(16b5+8b4)",        lambda sv: (2*sv - 1)*(16*b6[5]+8*b6[4]),     0, {3: 2, 4: 2}, -24),
            ("(2s-1)*(24b5+8b4)",        lambda sv: (2*sv - 1)*(24*b6[5]+8*b6[4]),     0, {3: 4, 4: 2}, -32),
            ("(2s-1)*(16b5+16b4)",       lambda sv: (2*sv - 1)*(16*b6[5]+16*b6[4]),    0, {4: 4}, -32),
            ("1-AND:(2s-1)*32*(b5&b4)",  lambda sv: (2*sv - 1)*32*(b6[5]&b6[4]),       1, {5: 2}, -32),
            ("1-AND:(2s-1)*(32b54+8b5)", lambda sv: (2*sv - 1)*(32*(b6[5]&b6[4])+8*b6[5]), 1, {3: 2, 5: 2}, -40),
            ("1-AND:(2s-1)*(16b54+16b5)",lambda sv: (2*sv - 1)*(16*(b6[5]&b6[4])+16*b6[5]), 1, {4: 4}, -32),
            ("1-AND:+64*(s&b5)-32*b5",   lambda sv: 64*(sv&b6[5]) - 32*b6[5],          1, {5: 1, 6: 1}, -32),
            ("1-AND:+64*(s&b5&b4)-32*(b5&b4)", lambda sv: 64*(sv&b6[5]&b6[4]) - 32*(b6[5]&b6[4]), 2, {5: 1, 6: 1}, -32),
            ("1-AND:+48*(s&b5&b4)-24*(b5&b4)", lambda sv: 48*(sv&b6[5]&b6[4]) - 24*(b6[5]&b6[4]), 2, {3: 1, 4: 2, 5: 1}, -24),
            ("2-AND:(2s-1)*(16b54+16b543)", lambda sv: (2*sv - 1)*(16*(b6[5]&b6[4])+16*(b6[5]&b6[4]&b6[3])), 2, {4: 4}, -32),
            ("exact_cub34",              lambda sv: (2*sv - 1)*np.rint(((av6+0.5)/64.0)**3 * 34.0).astype(np.int64), 9, {}, 0),
        ]
        print(f"\n=== L=7 [{hname}] A6_new (6 BITS!) RECOVER SEARCH ===")
        hits = []
        for lbits in (4, 5, 6, 7):
            mask_L = ((1 << lbits) - 1) << (7 - lbits)
            val = 128 * q + (L_out & mask_L)
            lo_r = np.full((2, 64), -10**9); hi_r = np.full((2, 64), 10**9)
            act = np.zeros((2, 64), dtype=bool)
            for sv in (0, 1):
                for av in range(64):
                    m = (s == sv) & (A6n == av)
                    if np.any(m):
                        act[sv, av] = True
                        lo_r[sv, av] = int(val[m].max()) - 128
                        hi_r[sv, av] = int(val[m].min()) + 127
            l_cols = {i: 1 for i in range(7 - lbits, 7)}
            for m16 in range(4):
                n16 = m16.bit_count()
                for m8 in range(4):
                    n8 = m8.bit_count()
                    D = D_hi + sum(w16[i][0] << 4 for i in range(2) if (m16 >> i) & 1) + sum(w8[i][0] << 3 for i in range(2) if (m8 >> i) & 1)
                    comp_wt = (512 + 256 + 256 + 128 + 96) + 16*n16 + 8*n8 + mask_L
                    for sname, sfn, ca, cc, coff in s_opts:
                        for bias in range(-64, 65, 4):
                            bad = 0
                            for sv in (0, 1):
                                ha = 64 * av6 - D + sfn(sv) + bias
                                bad += int(np.sum(act[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                            if bad == 0:
                                const_tot = bias - comp_wt + coff
                                rem256 = const_tot % 256
                                cb = {
                                    0: l_cols.get(0, 0), 1: l_cols.get(1, 0), 2: l_cols.get(2, 0),
                                    3: n8 + l_cols.get(3, 0) + cc.get(3, 0),
                                    4: n16 + l_cols.get(4, 0) + cc.get(4, 0),
                                    5: 3 + l_cols.get(5, 0) + cc.get(5, 0),
                                    6: 1 + 2 + l_cols.get(6, 0) + cc.get(6, 0),
                                    7: 1 + 2 + 1,
                                    8: 1 + 1, 9: 1 + 1, 10: 1, 11: 1,
                                }
                                min_c = next(p for p in range(0, 8) if cb[p] > 0 or ((rem256 >> p) & 1))
                                ac256, cout = exact_compressor_cost(cb, rem256, min_c, 7)
                                aall, _ = exact_compressor_cost(cb, rem256, min_c, 11)
                                hits.append((aall + ca, ac256 + ca, cout, lbits, m16, m8, sname, bias, const_tot, rem256))
                                break
        hits.sort()
        print(f"  Found {len(hits)} ZERO-ERROR A6_new hits! Top 10 (all_ANDs, c256_ANDs, cout, lbits, m16, m8, sname, bias, const, rem256):")
        for x in hits[:10]:
            print("   ", x)

def test_l6_a7():
    t_all, sq, c3 = formula(0)
    H = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p = np.unique(db["p"].astype(np.int64))
    T = p >> 6; L = p & 63
    h = H[T + 8192]; q = (L + h) >> 6; L_out = (L + h) & 63; T_new = T + q
    s = (T < 0).astype(np.int64)
    Mn = np.where(T_new < 0, ~T_new, T_new)
    A7n = Mn >> 6  # ONLY 7 BITS!!
    av7 = np.arange(128, dtype=np.int64); b7 = [(av7 >> i) & 1 for i in range(7)]
    D_hi = np.zeros(128, dtype=np.int64)
    for j in range(7):
        for k in range(j + 1, 7):
            if j + k >= 6:  # wt >= 16 (12 XORs!)
                D_hi += (b7[j] ^ b7[k]) << (j + k - 2)
    w8 = [(b7[0]^b7[5], "0^5"), (b7[1]^b7[4], "1^4"), (b7[2]^b7[3], "2^3")]
    w4 = [(b7[0]^b7[4], "0^4"), (b7[1]^b7[3], "1^3")]
    s_opts = [
        ("0",                        lambda sv: 0*b7[6],                           0, {}, 0),
        ("(2s-1)*16*b6",             lambda sv: (2*sv - 1)*16*b7[6],               0, {4: 2}, -16),
        ("(2s-1)*32*b6",             lambda sv: (2*sv - 1)*32*b7[6],               0, {5: 2}, -32),
        ("(2s-1)*(16b6+8b5)",        lambda sv: (2*sv - 1)*(16*b7[6]+8*b7[5]),     0, {3: 2, 4: 2}, -24),
        ("(2s-1)*(16b6+16b5)",       lambda sv: (2*sv - 1)*(16*b7[6]+16*b7[5]),    0, {4: 4}, -32),
        ("1-AND:(2s-1)*32*(b6&b5)",  lambda sv: (2*sv - 1)*32*(b7[6]&b7[5]),       1, {5: 2}, -32),
        ("1-AND:(2s-1)*(16b65+16b6)",lambda sv: (2*sv - 1)*(16*(b7[6]&b7[5])+16*b7[6]), 1, {4: 4}, -32),
        ("1-AND:(2s-1)*(24b65+8b6)", lambda sv: (2*sv - 1)*(24*(b7[6]&b7[5])+8*b7[6]), 1, {3: 4, 4: 2}, -32),
        ("2-AND:(2s-1)*(16b65+8b64+8b6)", lambda sv: (2*sv - 1)*(16*(b7[6]&b7[5])+8*(b7[6]&b7[4])+8*b7[6]), 2, {3: 4, 4: 2}, -32),
        ("2-AND:(2s-1)*(16b65+16b654)",   lambda sv: (2*sv - 1)*(16*(b7[6]&b7[5])+16*(b7[6]&b7[5]&b7[4])), 2, {4: 4}, -32),
        ("exact_cub33",              lambda sv: (2*sv - 1)*np.rint(((av7+0.5)/128.0)**3 * 33.0).astype(np.int64), 9, {}, 0),
    ]
    print("\n=== L=6 [p0.npy] A7_new (7 BITS!) RECOVER SEARCH ===")
    hits = []
    for lbits in (4, 5, 6):
        mask_L = ((1 << lbits) - 1) << (6 - lbits)
        val = 64 * q + (L_out & mask_L)
        lo_r = np.full((2, 128), -10**9); hi_r = np.full((2, 128), 10**9)
        act = np.zeros((2, 128), dtype=bool)
        for sv in (0, 1):
            for av in range(128):
                m = (s == sv) & (A7n == av)
                if np.any(m):
                    act[sv, av] = True
                    lo_r[sv, av] = int(val[m].max()) - 64
                    hi_r[sv, av] = int(val[m].min()) + 63
        l_cols = {i: 1 for i in range(6 - lbits, 6)}
        for m8 in range(8):
            n8 = m8.bit_count()
            for m4 in (0, 3):
                n4 = m4.bit_count()
                D = D_hi + sum(w8[i][0] << 3 for i in range(3) if (m8 >> i) & 1) + sum(w4[i][0] << 2 for i in range(2) if (m4 >> i) & 1)
                comp_wt = (512 + 256 + 256 + 128 + 96 + 48) + 8*n8 + 4*n4 + mask_L
                for sname, sfn, ca, cc, coff in s_opts:
                    for bias in range(-48, 49, 2):
                        bad = 0
                        for sv in (0, 1):
                            ha = 32 * av7 - D + sfn(sv) + bias
                            bad += int(np.sum(act[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                        if bad == 0:
                            const_tot = bias - comp_wt + coff
                            rem128 = const_tot % 128
                            cb = {
                                0: l_cols.get(0, 0), 1: l_cols.get(1, 0),
                                2: n4 + l_cols.get(2, 0),
                                3: n8 + l_cols.get(3, 0) + cc.get(3, 0),
                                4: 3 + l_cols.get(4, 0) + cc.get(4, 0),
                                5: 1 + 3 + l_cols.get(5, 0) + cc.get(5, 0),
                                6: 1 + 2 + 1,
                                7: 1 + 2, 8: 1 + 1, 9: 1 + 1, 10: 1, 11: 1,
                            }
                            min_c = next(p for p in range(0, 7) if cb[p] > 0 or ((rem128 >> p) & 1))
                            ac128, cout = exact_compressor_cost(cb, rem128, min_c, 6)
                            aall, _ = exact_compressor_cost(cb, rem128, min_c, 11)
                            hits.append((aall + ca, ac128 + ca, cout, lbits, m8, m4, sname, bias, const_tot, rem128))
                            break
    hits.sort()
    print(f"  Found {len(hits)} ZERO-ERROR A7_new hits! Top 10 (all_ANDs, c128_ANDs, cout, lbits, m8, m4, sname, bias, const, rem128):")
    for x in hits[:10]:
        print("   ", x)

if __name__ == "__main__":
    test_l7_a6()
    test_l6_a7()
