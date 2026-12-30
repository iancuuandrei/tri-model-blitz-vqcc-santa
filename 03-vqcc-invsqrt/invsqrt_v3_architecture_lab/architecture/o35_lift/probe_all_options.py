# SPDX-License-Identifier: Apache-2.0
"""Fast comprehensive probe of exact AND counts across ALL 4 architectures:
  1. L=6 6+2 (p0.npy): Forward C_hi/q_hi + Reverse (A8 X_rec, A7 X_rec, Two-stage k7+T1)
  2. L=6 6+3 (p0.npy): Forward C_hi3 (A5 BOTH sides!) + Reverse (recover T[1..2] + C_hi3)
  3. L=7 7+2 (T1_j61_L7_D16h_4q2and): Forward C_hi (A5+s or A6 BOTH sides!) + Reverse (A7_new + 1 bit L_out!)
  4. L=7 7+3 (T1_j61_L7_D16h_4q2and): Forward C_hi3 (A4 BOTH sides!) + Reverse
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

def main():
    # =========================================================================
    # PART 1: L=7 (T1_j61_L7_D16h_4q2and) EXACT BIPOLAR FORMULAS FOR LIFT & RECOVER!
    # =========================================================================
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    c7 = next(x for x in curves if x["name"] == "T1_j61_L7_D16h_4q2and")
    meta = c7["meta"]
    res7 = build_table(meta["L"], meta["D"], meta["keep_half"], meta["max_i"], meta["cubic"], meta["ub"], meta["step4"])
    arrs = [x for x in res7 if isinstance(x, np.ndarray) and len(x) == 8192]
    f_even7 = arrs[1] if len(arrs) > 1 and np.all((arrs[1] & 1) == 0) else arrs[0]
    H7 = f_even7 >> 1
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    T7 = p7 >> 7; L7 = p7 & 127
    h7 = H7[T7 + 4096]; q7 = (L7 + h7) >> 7; L7_out = (L7 + h7) & 127; T7_new = T7 + q7
    s7 = (T7 < 0).astype(np.int64)
    M7 = np.where(T7 < 0, ~T7, T7); M7n = np.where(T7_new < 0, ~T7_new, T7_new)
    print("=== PART 1: L=7 (T1_j61_L7_D16h_4q2and) EXACT LIFT & RECOVER FORMULAS ===")
    print(f"  T7 range: [{T7.min()}, {T7.max()}], T7_new range: [{T7_new.min()}, {T7_new.max()}]")
    print(f"  q7 == -1 count: {int(np.sum(q7 == -1))}, q7 == 32 count: {int(np.sum(q7 == 32))}")
    print(f"  C_hi = ((T7&3)+q7)>>2 range: [{(((T7&3)+q7)>>2).min()}, {(((T7&3)+q7)>>2).max()}] (count == -1: {int(np.sum((((T7&3)+q7)>>2) < 0))})")
    # Check where q7 == -1 occurs!
    if np.any(q7 == -1):
        m_neg = q7 == -1
        print(f"  q7==-1 details: T7 in [{T7[m_neg].min()},{T7[m_neg].max()}], L7 in [{L7[m_neg].min()},{L7[m_neg].max()}], h7={np.unique(h7[m_neg])}")

    # 1A. L=7 7+2 LIFT on (s, A5 = M7 >> 7) (ONLY 5 BITS + s!!):
    A5_7 = M7 >> 7  # 5 bits: 0..31!
    glo = np.full((2, 32), -999); ghi = np.full((2, 32), 999)
    for sv in (0, 1):
        for av in range(32):
            m = (s7 == sv) & (A5_7 == av)
            if np.any(m):
                glo[sv, av] = q7[m].max() - 3
                ghi[sv, av] = q7[m].min()
    print(f"  L=7 7+2 (s, A5): feasible={bool(np.all(glo <= ghi))}, min_slack={int((ghi-glo).min())}")
    av5 = np.arange(32, dtype=np.int64)
    b5 = [(av5 >> i) & 1 for i in range(5)]
    # Exact: A5^2 + A5 = 32*A5 - sum_{0<=j<k<=4} (b_j^b_k)*2^(j+k)
    # In units of q7 (~A5^2 / 32): (A5^2 + A5)/32 = A5 - sum (b_j^b_k)*2^(j+k-5)
    # Scaled by 32 (so 1 unit of q7 = 32, 1 unit of q7>>2 = 128!):
    D5_hi = ((b5[3]^b5[4])<<7) + ((b5[2]^b5[4])<<6) + (((b5[1]^b5[4])+(b5[2]^b5[3]))<<5)
    w16_c = [(b5[0]^b5[4], "0^4"), (b5[1]^b5[3], "1^3")]
    w8_c  = [(b5[0]^b5[3], "0^3"), (b5[1]^b5[2], "1^2")]
    best7_lift = []
    for m16 in range(4):
        n16 = m16.bit_count()
        d16 = sum(w16_c[i][0] << 4 for i in range(2) if (m16 >> i) & 1)
        for m8 in range(4):
            n8 = m8.bit_count()
            d8 = sum(w8_c[i][0] << 3 for i in range(2) if (m8 >> i) & 1)
            D = D5_hi + d16 + d8
            comp_wt = 128 + 64 + 64 + 16*n16 + 8*n8
            for cs in (-32, -24, -16, -8, 0):
                sb = {3: 0, 4: 0, 5: 0}
                if cs == -32: sb[5] = 1
                elif cs == -24: sb[4] = 1; sb[3] = 1
                elif cs == -16: sb[4] = 1
                elif cs == -8: sb[3] = 1
                for c0_v in range(-64, 65, 8):
                    bad = 0
                    for sv in (0, 1):
                        g = (32 * av5 - D + cs * sv + c0_v) >> 5
                        bad += int(np.sum((g < glo[sv]) | (g > ghi[sv])))
                    if bad == 0:
                        # q_hi = (32*A5 - D + cs*s + c0 + 32*(3 - q_lo)) >> 7!
                        # C_hi = (32*A5 - D + cs*s + c0 + 32*(t_lo + 3 - tn_lo)) >> 7!
                        const_tot = c0_v - comp_wt + cs
                        rem128 = const_tot % 128
                        cb_q = {3: n8 + sb[3], 4: n16 + sb[4], 5: 1 + 2 + sb[5] + 1, 6: 1 + 1 + 1, 7: 1 + 1, 8: 1, 9: 1}
                        cb_C = dict(cb_q); cb_C[5] += 1; cb_C[6] += 1
                        min_c = 3 if (cb_q[3] > 0 or (rem128 & 8)) else 4
                        aq, _ = exact_compressor_cost(cb_q, rem128, min_c, 9)
                        aC, _ = exact_compressor_cost(cb_C, rem128, min_c, 9)
                        best7_lift.append((aq, aC, m16, m8, cs, c0_v, const_tot, rem128))
    best7_lift.sort()
    print(f"  L=7 7+2 LIFT on (s, A5) bipolar 0-error hits={len(best7_lift)}! Top 5 (q_hi_ANDs, C_hi_ANDs, m16, m8, cs, c0, const, rem128):")
    for x in best7_lift[:5]:
        print("   ", x)

    # 1B. L=7 7+2 LIFT on A6 (6 bits, NO s, BOTH SIDES!!):
    A6_7o = M7 >> 6; A6_7n = M7n >> 6
    glo6 = np.full(64, -999); ghi6 = np.full(64, 999)
    for A6c in (A6_7o, A6_7n):
        for av in range(64):
            m = (A6c == av)
            if np.any(m):
                glo6[av] = max(glo6[av], int(q7[m].max()) - 3)
                ghi6[av] = min(ghi6[av], int(q7[m].min()))
    print(f"  L=7 7+2 A6 (NO s, BOTH SIDES!): feasible={bool(np.all(glo6 <= ghi6))}, min_slack={int((ghi6-glo6).min())}")
    # Check bipolar on A6 (32*A6 - D6)/64? Wait: A6^2/128 = (64*A6 - D)/128!
    av6 = np.arange(64, dtype=np.int64); b6 = [(av6 >> i) & 1 for i in range(6)]
    D6_7 = ((b6[4]^b6[5])<<9) + ((b6[3]^b6[5])<<8) + (((b6[2]^b6[5])+(b6[3]^b6[4]))<<7)
    w64_c = [(b6[1]^b6[5], "1^5"), (b6[2]^b6[4], "2^4")]
    best7_both = []
    for m64 in range(4):
        n64 = m64.bit_count()
        D = D6_7 + sum(w64_c[i][0] << 6 for i in range(2) if (m64 >> i) & 1)
        comp_wt = 512 + 256 + 256 + 64*n64
        for c0_v in range(-128, 129, 32):
            g = (64 * av6 - D + c0_v) >> 7
            if np.all((g >= glo6) & (g <= ghi6)):
                const_tot = c0_v - comp_wt
                rem512 = const_tot % 512
                # q_hi = (64*A6 - D + c0 + 128*(3 - q_lo)) >> 9!
                cb_q = {6: 1 + n64, 7: 1 + 2 + 1, 8: 1 + 1 + 1, 9: 1 + 1, 10: 1, 11: 1}
                cb_C = dict(cb_q); cb_C[7] += 1; cb_C[8] += 1
                aq, _ = exact_compressor_cost(cb_q, rem512, 6, 11)
                aC, _ = exact_compressor_cost(cb_C, rem512, 6, 11)
                best7_both.append((aq, aC, m64, c0_v, const_tot, rem512))
    best7_both.sort()
    print(f"  L=7 7+2 A6 BOTH-SIDES (NO s!) bipolar 0-error hits={len(best7_both)}! Top 5 (q_hi_ANDs, C_hi_ANDs, m64, c0, const, rem512):")
    for x in best7_both[:5]:
        print("   ", x)

    # 1C. L=7 7+2 RECOVER on A7_new = M7n >> 5 (7 BITS!! NOT 8!!):
    A7_7n = M7n >> 5  # 7 bits: 0..127!
    av7 = np.arange(128, dtype=np.int64); b7 = [(av7 >> i) & 1 for i in range(7)]
    # Exact: H7 ~ A7^2 / 4 = 32*A7 - sum_{j<k} (b_j^b_k)*2^(j+k-2) (in units of H7, where 1 q7 = 128!)
    # Scale by 1 (128 per q7, 256 per q7>>1!):
    # Wait: in units of H7, 1 unit of q7 = 128! So q7 >> 1 = (H7_app - L_top + 128*(~c0)) >> 8!!
    D7_7 = np.zeros(128, dtype=np.int64)
    for j in range(7):
        for k in range(j + 1, 7):
            if j + k >= 6:  # wt >= 16!
                D7_7 += (b7[j] ^ b7[k]) << (j + k - 2)
    w16_7 = [(b7[0]^b7[6], "0^6"), (b7[1]^b7[5], "1^5"), (b7[2]^b7[4], "2^4")]
    D7_7_hi = np.zeros(128, dtype=np.int64)
    for j in range(7):
        for k in range(j + 1, 7):
            if j + k >= 7:  # wt >= 32! (ONLY 9 XORs!!)
                D7_7_hi += (b7[j] ^ b7[k]) << (j + k - 2)
    best7_rec = []
    for lbits in (1, 2, 3):
        mask_L = ((1 << lbits) - 1) << (7 - lbits)
        val = 128 * q7 + (L7_out & mask_L)
        lo_r = np.full((2, 128), -10**9); hi_r = np.full((2, 128), 10**9)
        act = np.zeros((2, 128), dtype=bool)
        for sv in (0, 1):
            for av in range(128):
                m = (s7 == sv) & (A7_7n == av)
                if np.any(m):
                    act[sv, av] = True
                    lo_r[sv, av] = int(val[m].max()) - 128
                    hi_r[sv, av] = int(val[m].min()) + 127
        l_cols = {i: 1 for i in range(7 - lbits, 7)}
        for m16 in range(8):
            n16 = m16.bit_count()
            D = D7_7_hi + sum(w16_7[i][0] << 4 for i in range(3) if (m16 >> i) & 1)
            comp_wt = (512 + 256 + 256 + 128 + 96) + 16 * n16 + mask_L
            for sname, sfn, c_ands, c_cols, c_off in [
                ("0-AND:0",                lambda sv: 0*b7[6],                           0, {}, 0),
                ("0-AND:+32*s",            lambda sv: 32*sv,                             0, {5: 1}, 0),
                ("0-AND:+48*s",            lambda sv: 48*sv,                             0, {4: 1, 5: 1}, 0),
                ("0-AND:(2s-1)*16*b6",     lambda sv: (2*sv - 1)*16*b7[6],               0, {4: 2}, -16),
                ("0-AND:(2s-1)*32*b6",     lambda sv: (2*sv - 1)*32*b7[6],               0, {5: 2}, -32),
                ("0-AND:(2s-1)*(16b6+16b5)", lambda sv: (2*sv - 1)*(16*b7[6]+16*b7[5]),  0, {4: 4}, -32),
                ("1-AND:32*(s&b6)-16*b6",  lambda sv: 32*(sv&b7[6]) - 16*b7[6],          1, {4: 1, 5: 1}, -16),
                ("1-AND:(2s-1)*32*(b6&b5)", lambda sv: (2*sv - 1)*32*(b7[6]&b7[5]),      1, {5: 2}, -32),
            ]:
                for bias in range(-128, 129, 16):
                    bad = 0
                    for sv in (0, 1):
                        ha = 32 * av7 - D + sfn(sv) + bias
                        bad += int(np.sum(act[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                    if bad == 0:
                        const_tot = bias - comp_wt + c_off
                        rem256 = const_tot % 256
                        # cols: 4(16), 5(32), 6(64), 7(128), 8(256=q[1]), 9(512), 10(1024), 11(2048)
                        cb = {
                            4: n16 + l_cols.get(4, 0) + c_cols.get(4, 0),
                            5: 1 + 3 + l_cols.get(5, 0) + c_cols.get(5, 0),
                            6: 1 + 2 + l_cols.get(6, 0),
                            7: 1 + 2 + 1,  # b2, 2 XORs, ~c0
                            8: 1 + 1,      # b3, 1 XOR
                            9: 1 + 1,      # b4, 1 XOR
                            10: 1,         # b5
                            11: 1,         # b6
                        }
                        min_c = 4 if (cb[4] > 0 or (rem256 & 16)) else 5
                        aq1, _ = exact_compressor_cost(cb, rem256, min_c, 7)
                        aall, _ = exact_compressor_cost(cb, rem256, min_c, 11)
                        best7_rec.append((aq1 + c_ands, aall + c_ands, lbits, m16, sname, bias, const_tot, rem256))
                        break
    best7_rec.sort()
    print(f"  L=7 RECOVER on A7_new 0-error hits={len(best7_rec)}! Top 8 (q1_ANDs, full_q_ANDs, lbits, m16, sname, bias, const, rem256):")
    for x in best7_rec[:8]:
        print("   ", x)

    # 1D. L=7 7+3 LIFT on A4 = M7 >> 8 (ONLY 4 BITS, NO s, BOTH SIDES!!):
    A4_7o = M7 >> 8; A4_7n = M7n >> 8
    lo4 = np.full(16, 999); hi4 = np.full(16, -999)
    for Ac in (A4_7o, A4_7n):
        for av in range(16):
            m = (Ac == av)
            if np.any(m):
                lo4[av] = min(lo4[av], int(q7[m].min())); hi4[av] = max(hi4[av], int(q7[m].max()))
    print(f"\n  L=7 7+3 A4 (ONLY 4 BITS, NO s, BOTH SIDES!): max_span={(hi4-lo4).max()}, intervals:")
    for av in range(16):
        print(f"    A4={av:2d}: q in [{lo4[av]:2d},{hi4[av]:2d}] (valid g in [{hi4[av]-7:2d},{lo4[av]:2d}])")

    # =========================================================================
    # PART 2: L=6 (p0.npy) CHECK 6+3 g5(A5) EXACT TINY CIRCUIT (5-BIT INPUT!)
    # =========================================================================
    t_all, sq, c3 = formula(0)
    H6 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    db6 = np.load(COUNCIL / "p0.npy", mmap_mode="r")
    p6 = np.unique(db6["p"].astype(np.int64))
    T6 = p6 >> 6; L6 = p6 & 63
    h6 = H6[T6 + 8192]; q6 = (L6 + h6) >> 6; L6_out = (L6 + h6) & 63; T6_new = T6 + q6
    M6 = np.where(T6 < 0, ~T6, T6); M6n = np.where(T6_new < 0, ~T6_new, T6_new)
    A5_6o = M6 >> 8; A5_6n = M6n >> 8
    lo5 = np.full(32, 999); hi5 = np.full(32, -999)
    for Ac in (A5_6o, A5_6n):
        for av in range(32):
            m = (Ac == av)
            if np.any(m):
                lo5[av] = min(lo5[av], int(q6[m].min())); hi5[av] = max(hi5[av], int(q6[m].max()))
    print("\n=== PART 2: L=6 6+3 A5 BOTH-SIDES (NO s!) INTERVALS ===")
    for av in range(32):
        # Check if multiple of 2 in [hi5-7, lo5]
        evens = [x for x in range(hi5[av] - 7, lo5[av] + 1) if x % 2 == 0]
        print(f"  A5={av:2d}: q in [{lo5[av]:2d},{hi5[av]:2d}], valid g in [{hi5[av]-7:2d},{lo5[av]:2d}], evens={evens}")

    # =========================================================================
    # PART 3: L=6 6+2 CHECK IF A6_new WORKS FOR LIFT TOO (AND IF SAME FORMULA WORKS BOTH SIDES ON A7!)
    # =========================================================================
    s6 = (T6 < 0).astype(np.int64)
    A6_6o = M6 >> 7; A6_6n = M6n >> 7
    glo_both = np.full((2, 64), -999); ghi_both = np.full((2, 64), 999)
    for Ac in (A6_6o, A6_6n):
        for sv in (0, 1):
            for av in range(64):
                m = (s6 == sv) & (Ac == av)
                if np.any(m):
                    glo_both[sv, av] = max(glo_both[sv, av], int(q6[m].max()) - 3)
                    ghi_both[sv, av] = min(ghi_both[sv, av], int(q6[m].min()))
    print(f"\n=== PART 3: L=6 6+2 BOTH-SIDES CHECK ON (s, A6) ===")
    print(f"  (s, A6) BOTH sides feasible? {bool(np.all(glo_both <= ghi_both))}, bad_buckets={int(np.sum(glo_both > ghi_both))}")
    for sv in (0, 1):
        for av in range(64):
            if glo_both[sv, av] > ghi_both[sv, av]:
                print(f"    conflict: s={sv} A6={av}: glo={glo_both[sv,av]} > ghi={ghi_both[sv,av]}")

if __name__ == "__main__":
    main()
