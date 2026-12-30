# SPDX-License-Identifier: Apache-2.0
"""Search for ultra-compact X_rec (e.g. +32*s instead of (2s-1)*cub!) and compare exact 6+2B, 6+2A, 6+3B costs."""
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

    av8 = np.arange(256, dtype=np.int64)
    b8 = [(av8 >> i) & 1 for i in range(8)]
    D8 = np.zeros(256, dtype=np.int64)
    for j in range(8):
        for k in range(j + 1, 8):
            if j + k >= 8:
                D8 += (b8[j] ^ b8[k]) << (j + k - 4)
    w8_cands = [(b8[0]^b8[7], "0^7"), (b8[1]^b8[6], "1^6"), (b8[2]^b8[5], "2^5"), (b8[3]^b8[4], "3^4")]

    # Test SIMPLE s-only terms (+cs*s, ZERO b7^~s, ZERO b6^~s, ZERO ANDs!) AND 1-bit cubic terms (s & b7, etc.)!!
    # Note: +cs*s (e.g. +32*s, +40*s, +48*s) adds ONLY 1-2 bits of s, NO b7^~s!
    # Also test: +32*(s & b7) (1 AND, ONLY 1 bit at col 5!) or +48*(s & b7) (1 AND, 2 bits!) or +32*(s & b7) + 16*(s & b6) etc.
    print("=== 1. ULTRA-COMPACT X_rec (TESTING PURE +cs*s AND 1-BIT CUBICS!) ===")
    s_terms = [
        ("0-AND:+32*s",           lambda sv: 32 * sv,                                0, {5: 1}, 0),
        ("0-AND:+40*s",           lambda sv: 40 * sv,                                0, {3: 1, 5: 1}, 0),
        ("0-AND:+48*s",           lambda sv: 48 * sv,                                0, {4: 1, 5: 1}, 0),
        ("0-AND:+24*s",           lambda sv: 24 * sv,                                0, {3: 1, 4: 1}, 0),
        ("0-AND:+16*s",           lambda sv: 16 * sv,                                0, {4: 1}, 0),
        ("1-AND:+32*(s&b7)",      lambda sv: 32 * (sv & b8[7]),                      1, {5: 1}, 0),
        ("1-AND:+48*(s&b7)",      lambda sv: 48 * (sv & b8[7]),                      1, {4: 1, 5: 1}, 0),
        ("1-AND:+40*(s&b7)",      lambda sv: 40 * (sv & b8[7]),                      1, {3: 1, 5: 1}, 0),
        ("1-AND:+32*(s&b7)+16*s", lambda sv: 32 * (sv & b8[7]) + 16 * sv,            1, {4: 1, 5: 1}, 0),
        ("1-AND:+32*(s&b7)+8*s",  lambda sv: 32 * (sv & b8[7]) + 8 * sv,             1, {3: 1, 5: 1}, 0),
        ("1-AND:+32*(s&b7)+16*~b7", lambda sv: 32 * (sv & b8[7]) - 16 * b8[7],       1, {4: 1, 5: 1}, -16),
        ("1-AND:+48*(s&b7)-16*b7",  lambda sv: 48 * (sv & b8[7]) - 16 * b8[7],       1, {4: 2, 5: 1}, -16),
        ("0-AND:16*(b7^~s)+16*s", lambda sv: (2*sv - 1) * 16 * b8[7],                0, {4: 2}, -16),
        ("0-AND:32*(b7^~s)+32*s", lambda sv: (2*sv - 1) * 32 * b8[7],                0, {5: 2}, -32),
        # WAIT: (2*s-1)*32*b7 = 32*(b7^~s) + 32*s - 32 -> ZERO bits in col 3 and col 4!!
        ("1-AND:32*(b7&b6^~s)+32*s", lambda sv: (2*sv - 1) * 32 * (b8[7] & b8[6]),   1, {5: 2}, -32),
        ("1-AND:16*(b7&b6^~s)+16*s", lambda sv: (2*sv - 1) * 16 * (b8[7] & b8[6]),   1, {4: 2}, -16),
        # WAIT: What about +32*(b7^~s) - 32*(~s)? Same as +32*(b7^~s) + 32*s - 32.
        # What about +32*(s & (b7&b6)) - 32*(~s & (b7&b6))? No, that's 2 ANDs!
        # WAIT: (2*s - 1) * 24 * (b7 & b6) = 16*(p^~s)+8*(p^~s)+16*s+8*s - 24
        # What about 0-AND: +32*(b7^~s) + 32*s (at col 5) ONLY, or +16*(b7^~s) + 16*s + 16*s = +16*(b7^~s) + 32*s?!
        ("0-AND:16*(b7^~s)+32*s", lambda sv: 16 * (b8[7] ^ (1 - sv)) + 32 * sv,      0, {4: 1, 5: 1}, 0),
        ("0-AND:16*(b7^~s)+24*s", lambda sv: 16 * (b8[7] ^ (1 - sv)) + 24 * sv,      0, {3: 1, 4: 2}, 0),
        ("0-AND:16*(b7^~s)+16*s+8*(b6^~s)+8*s", lambda sv: (2*sv - 1)*(16*b8[7] + 8*b8[6]), 0, {3: 2, 4: 2}, -24),
        # CHECK PURE POSITIVE +48*(s&b7) or +32*(s&b7) - 16*(~s & b7)? Notice:
        #   32*(s & b7) - 16*(b7) = 16*(2*s - 1)*b7! Wait: 32*(s&b7) + 16*(~b7) - 16 = 16*(2*s - 1)*b7!!
        #   THAT'S ONLY 1 BIT AT COL 5 (s&b7) AND 1 BIT AT COL 4 (~b7), ZERO BITS AT COL 3!!
        # CHECK +32*(s&b7&b6) + 16*(~b7):
        ("2-AND:32*(s&b7&b6)-16*b7", lambda sv: 32*(sv & b8[7] & b8[6]) - 16*b8[7],  2, {4: 1, 5: 1}, -16),
    ]

    best = []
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
        l_cols = {i: 1 for i in range(6 - lbits, 6)}

        for m8 in range(16):
            n8 = m8.bit_count()
            D = D8 + sum(w8_cands[i][0] << 3 for i in range(4) if (m8 >> i) & 1)
            nms8 = [w8_cands[i][1] for i in range(4) if (m8 >> i) & 1]
            comp_wt = 1296 + n8 * 8 + mask_L
            for sname, sfn, c_ands, c_cols, c_off in s_terms:
                for bias in range(-64, 65, 8):
                    bad = 0
                    for sv in (0, 1):
                        ha = 16 * av8 - D + sfn(sv) + bias
                        bad += int(np.sum(active[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                    if bad == 0:
                        const_tot = bias - comp_wt + c_off
                        rem128 = const_tot % 128
                        cb = {
                            3: n8 + l_cols.get(3, 0) + c_cols.get(3, 0),
                            4: 1 + 3 + l_cols.get(4, 0) + c_cols.get(4, 0),
                            5: 1 + 3 + l_cols.get(5, 0) + c_cols.get(5, 0),
                            6: 1 + 2 + 1,  # a2, 2 XORs, ~c0
                            7: 1 + 2,
                            8: 1 + 1,
                            9: 1 + 1,
                            10: 1,
                            11: 1,
                        }
                        min_c = 3 if (cb[3] > 0 or (rem128 & 8)) else 4
                        aq1, _ = exact_compressor_cost(cb, rem128, min_c, 6)
                        aall, _ = exact_compressor_cost(cb, rem128, min_c, 11)
                        best.append((aall + c_ands, aq1 + c_ands, lbits, nms8, sname, bias, const_tot, rem128))
                        break
    best.sort()
    print(f"  Found {len(best)} ZERO-ERROR ultra-compact X_rec formulas! Top 10 (full_q_ANDs, q1_ANDs, ...):")
    for x in best[:10]:
        print("   ", x)

    # =========================================================================
    # 2. ALSO CHECK: CAN WE DROP ONE BIT FROM D6 OR D7 IN X_rec OR LIFT?!
    # =========================================================================
    # Wait: check 6+2 LIFT with +48*(~s) vs +32*(~s) + 16*(~s) AND with 1-AND -32*(s&a5)!
    print("\n=== 2. CHECKING IF 1-AND SIGN TERM IN LIFT DROPS WEIGHT-16 TERMS COMPLETELY!! ===")
    glo = np.zeros((2, 64), dtype=np.int64)
    ghi = np.zeros((2, 64), dtype=np.int64)
    for sv in (0, 1):
        for av in range(64):
            m = (s == sv) & (A6 == av)
            glo[sv, av] = q[m].max() - 3
            ghi[sv, av] = q[m].min()
    av6 = np.arange(64, dtype=np.int64)
    b6 = [(av6 >> i) & 1 for i in range(6)]
    D5 = (((b6[4]^b6[5])<<9) + ((b6[3]^b6[5])<<8) + (((b6[2]^b6[5])+(b6[3]^b6[4]))<<7)
          + (((b6[1]^b6[5])+(b6[2]^b6[4]))<<6) + (((b6[0]^b6[5])+(b6[1]^b6[4])+(b6[2]^b6[3]))<<5))
    # Remember D5 had ONLY 1 failing bucket! Test adding -32*a5 or -32*(s&a5) or -64*(s&a5&a4)!
    for label, fn, extra_ands, cols_extra in [
        ("-32*s - 32*a5",              lambda sv: -32*sv - 32*b6[5],                 0, {5: 2}),
        ("-64*(s&a5) - 32*a5",         lambda sv: -64*(sv & b6[5]) - 32*b6[5],       1, {5: 1, 6: 1}),
        ("-32*(s&a5) - 32*s",          lambda sv: -32*(sv & b6[5]) - 32*sv,          1, {5: 2}),
        ("-32*(s&a5) - 32*a5",         lambda sv: -32*(sv & b6[5]) - 32*b6[5],       1, {5: 2}),
        ("-64*(s&a5&a4) - 32*a5",      lambda sv: -64*(sv & b6[5] & b6[4]) - 32*b6[5], 2, {5: 1, 6: 1}),
        ("-64*(s&a5&a4) - 32*s",       lambda sv: -64*(sv & b6[5] & b6[4]) - 32*sv,  2, {5: 1, 6: 1}),
        ("-32*(s&a5&a4) - 32*s - 32*a5", lambda sv: -32*(sv & b6[5] & b6[4]) - 32*sv - 32*b6[5], 2, {5: 3}),
    ]:
        for c0_v in range(-128, 129, 16):
            bad = 0
            for sv in (0, 1):
                g = (64 * av6 - D5 + fn(sv) + c0_v) >> 6
                bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
            if bad == 0:
                print(f"  0-ERROR LIFT D5 (ZERO wt-16!!): {label}, c0={c0_v}, extra_ands={extra_ands}!")
                break

    # =========================================================================
    # 3. ALSO CHECK DIRECTLY: 6+3 INTERFACE LIFT COST (g5 on A5, NO s, BOTH SIDES!)
    # =========================================================================
    print("\n=== 3. EXACT 6+3 INTERFACE LIFT COST (FOR COMPARISON) ===")
    A5 = M >> 8
    av5 = np.arange(32, dtype=np.int64)
    b5 = [(av5 >> i) & 1 for i in range(5)]
    D4_5 = ((b5[3]^b5[4])<<7) + ((b5[2]^b5[4])<<6) + (((b5[1]^b5[4])+(b5[2]^b5[3]))<<5) + (((b5[0]^b5[4])+(b5[1]^b5[3]))<<4)
    # 32*av5 - D4_5 - 64, >> 4 gives g5 in [0, 62] with 0 <= q - g5 <= 7 on BOTH sides!
    # So q >> 3 = (32*av5 - D4_5 - 64 + 16*(7 - q_mod8)) >> 7!
    # Check complemented weight of D4_5: 128 + 64 + 2*32 + 2*16 = 288!
    # const = -64 - 288 = -352 = -3*128 + 32!
    # Columns 4(16), 5(32), 6(64), 7(128=q[3]), 8(256=q[4]), 9(512=q[5]):
    #   col 4: 2 XORs + ~q0 = 3 bits (1 AND, 1 carry)
    #   col 5: a0 + 2 XORs + ~q1 + const 1 + 1 cin = 5 bits + 1 (2 ANDs, 3 carries)
    #   col 6: a1 + 1 XOR + ~q2 + 3 cin = 6 bits (3 ANDs, 3 carries)
    #   col 7: a2 + 1 XOR + 3 cin = 5 bits (2 ANDs, 2 carries)
    #   col 8: a3 + 2 cin = 3 bits (1 AND, 1 carry)
    #   col 9: a4 + 1 cin = 2 bits (1 AND, 1 carry)
    # Total = 1+2+3+2+1+1 = 10 ANDs (with bipolar; even less with direct 5-var Boolean DAG ~5-7 ANDs!)
    cb_63 = {4: 3, 5: 4, 6: 3, 7: 2, 8: 1, 9: 1}
    a63, _ = exact_compressor_cost(cb_63, 32, 4, 9)
    print(f"  6+3 bipolar q>>3 (BOTH sides, NO s): {a63} ANDs (and direct XOR-AND DAG on 5 vars is ~5-7 ANDs!)")

if __name__ == "__main__":
    main()
