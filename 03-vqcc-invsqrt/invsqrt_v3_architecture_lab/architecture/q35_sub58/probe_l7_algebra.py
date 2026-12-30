# SPDX-License-Identifier: Apache-2.0
"""Test L=7 (T1_j61_L7_D16h_4q2and) exact algebraic LIFT forward + RECOVER reverse AND counts,
and check if shifting H to [0, 3967] (strictly 0 <= C <= 31 => 3-bit unsigned high[0..2] in 0..7!)
still passes all 3,133,452 inputs with huge margin!"""
import os, sys, json
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
C58 = ARCH / "council58"
CURVE = ARCH / "o35_curve"
sys.path[:0] = [str(C58), str(C58 / "engine"), str(ARCH / "neon58_short"), str(CURVE)]

from verify_full_domain_taps import build_table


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
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    rec = [r for r in curves if r["name"] == "T1_j61_L7_D16h_4q2and"][0]
    m = rec["meta"]
    p_j61 = np.load(CURVE / "p_j6_1.npy", mmap_mode="r")
    p_u = np.unique(p_j61["p"].astype(np.int64))

    res = build_table(m["L"], m["D"], m["keep_half"], m["max_i"], m["cubic"], m["ub"], m["step4"])
    f_even = res[1]
    H_arr = f_even >> 1  # length 8192 for T in [-4096, 4095]

    T = p_u >> 7
    L = p_u & 127
    h = H_arr[T + 4096]
    print(f"Original T1_j61_L7: H in [{h.min()}, {h.max()}], C=(L+H)>>7 in [{((L+h)>>7).min()}, {((L+h)>>7).max()}]")
    print(f"  Count of P with H < 0: {int(np.sum(h < 0))}, C == 32: {int(np.sum(((L+h)>>7) == 32))}")
    print(f"  Max |T| where C == 32: T in [{T[((L+h)>>7)==32].min()}, {T[((L+h)>>7)==32].max()}]")

    # Shift H by +1 (i.e. ub = +1 instead of -1 -> H in [0, 4064]) and check C range!
    H_pos = H_arr + 1
    h_p = H_pos[T + 4096]
    C = (L + h_p) >> 7
    L_out = (L + h_p) & 127
    T_new = T + C
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)        # 12-bit unsigned (0..4095)
    M_new = np.where(T_new < 0, ~T_new, T_new)  # 12-bit unsigned

    # =========================================================================
    # 1. FORWARD LIFT ON L=7: q_hi = C >> 2 (in [0, 8]) from A5 = M >> 7 (5 bits!) or A6 = M >> 6 (6 bits!)
    # =========================================================================
    print("\n=== 1. FORWARD LIFT (q_hi = C >> 2) BIPOLAR FORMULA ON L=7 (12-bit M!) ===")
    # On L=7, H_pos(T) ≈ (M/4096)^2 * 4096 = M^2 / 4096!
    # Wait: M is 12 bits (0..4095)! Write A6 = M >> 6 (6 bits, 0..63), or A5 = M >> 7 (5 bits, 0..31)!
    # Notice: C = (L + H) >> 7 ≈ M^2 / 2^19 = (A6 * 64)^2 / 2^19 = A6^2 / 128!!
    # Wait: C >> 2 ≈ A6^2 / 512 = A5^2 / 128!
    # Check bipolar formula on A5 (5 bits!! 0..31) + s + carry[0..1]!!
    for k_bits in (5, 6):
        Ak = M >> (12 - k_bits)
        # Note: A_k^2 = 2^(k-1)*A_k - sum_{0<=i<j<k} (a_i^a_j)*2^(i+j) + const!
        # Let's test exact bipolar approximation of 4*C (= (L+H)>>5) from A_k!
        # We want ha(s, A_k) such that (ha - carry2) >> 2 == C >> 2, i.e., ha in [4*(C>>2) + carry2, 4*(C>>2) + carry2 + 3]?!
        # Wait: C = 4*q_hi + carry2, so q_hi = (ha + (3 - carry2)) >> 2  iff  ha in [4*q_hi + carry2 - 3, 4*q_hi + carry2] = [C - 3, C]!
        # YES!! We simply need an integer function ha(s, A_k) such that  C - 3 <= ha(s, A_k) <= C  for ALL legal (s, A_k, C)!!
        # Wait: that is ha in [C_max(s, A_k) - 3, C_min(s, A_k)]!!
        nA = 1 << k_bits
        lo = np.full((2, nA), -10**9, dtype=np.int64)
        hi = np.full((2, nA), 10**9, dtype=np.int64)
        act = np.zeros((2, nA), dtype=bool)
        for sv in (0, 1):
            for av in range(nA):
                mask = (s == sv) & (Ak == av)
                if np.any(mask):
                    act[sv, av] = True
                    lo[sv, av] = int(C[mask].max()) - 3
                    hi[sv, av] = int(C[mask].min())
        infeas = int(np.sum(act & (lo > hi)))
        print(f"  A{k_bits} ({k_bits} bits) + s: max(C)-min(C) > 3 count = {infeas} (0 means a PURE A{k_bits}+s function works!)")
        if infeas == 0:
            # Find the simplest bipolar formula for ha(s, A_k) in [lo, hi]!
            av_all = np.arange(nA, dtype=np.int64)
            b = [(av_all >> i) & 1 for i in range(k_bits)]
            # Exact bipolar square on k_bits:
            # (2*A + 1)^2 = 4*A^2 + 4*A + 1.
            # Actually: sum_{0<=i<j<k} (b_i ^ b_j) * 2^(i+j) = 2^(k-1)*(2^k - 1) - (A^2 - ...) -> wait:
            # In standard bipolar: let D_k = sum_{i<j} (b_i ^ b_j) * 2^(i+j).
            # Then A * (2^k - 1 - A) = ... wait: (2*A - (2^k - 1))^2 = (2^k - 1)^2 - 4 * sum_{i<j} (b_i ^ b_j) * 2^(i+j)!!
            # Wait: check! Let x_i = 2*b_i - 1 in {-1, +1}. Then sum x_i 2^i = 2*A - (2^k - 1).
            # Its square is sum 4^i + 2 * sum_{i<j} x_i x_j 2^(i+j).
            # Since x_i x_j = 1 - 2*(b_i ^ b_j):
            #   (2*A - (2^k - 1))^2 = (2^k - 1)^2 - 4 * sum_{i<j} (b_i ^ b_j) * 2^(i+j)
            #   => A^2 = (2^k - 1)*A - sum_{i<j} (b_i ^ b_j) * 2^(i+j) !!
            # Divide by 2^(2*k - 5): C ≈ 32 * (A / 2^k)^2 = A^2 / 2^(2*k - 5)!
            # Scale by 2^5 (or 2^6): 32 * C ≈ 2^(10 - 2*k) * A^2!
            # Wait: for k=5 (nA=32): C ≈ A5^2 / 32!  So 32*C ≈ 31*A5 - sum_{i<j} (b_i^b_j)*2^(i+j)!
            # Even cleaner: 32*A5 - D5!
            if k_bits == 5:
                D_hi = np.zeros(32, dtype=np.int64)
                for i in range(5):
                    for j in range(i + 1, 5):
                        if i + j >= 3:
                            D_hi += (b[i] ^ b[j]) << (i + j)
                # Test linear scale + s term!
                # Recall C ≈ 32 * (A5/32)^2 + cubic(±0.5)! So in units of 32*C:
                #   32*A5 - D_hi + cs*(1-s) + bias  (then >> 5 -> ha!)
                found = []
                for drop_w3 in (0, 1, 2):  # i+j == 3 is (0^3, 1^2) -> 2 terms of wt 8
                    for m3 in range(4):
                        if m3.bit_count() != 2 - drop_w3: continue
                        D_t = np.zeros(32, dtype=np.int64)
                        for i in range(5):
                            for j in range(i + 1, 5):
                                if i + j >= 4: D_t += (b[i] ^ b[j]) << (i + j)
                        if m3 & 1: D_t += (b[0] ^ b[3]) << 3
                        if m3 & 2: D_t += (b[1] ^ b[2]) << 3
                        for cs in range(0, 48, 8):
                            for bias in range(-64, 65, 8):
                                bad = 0
                                for sv in (0, 1):
                                    ha = (32 * av_all - D_t + cs * (1 - sv) + bias) >> 5
                                    bad += int(np.sum(act[sv] & ((ha < lo[sv]) | (ha > hi[sv]))))
                                if bad == 0:
                                    found.append((drop_w3, m3, cs, bias))
                                    break
                            if found and len(found) >= 5: break
                        if found and len(found) >= 5: break
                print(f"    5-BIT BIPOLAR A5 FORMULA HITS: {len(found)}! Examples (drop_w3, m3, cs, bias): {found[:5]}")
                if found:
                    drop_w3, m3, cs, bias = found[0]
                    # Count exact ANDs to compute q_hi = (32*A5 - D_t + cs*(1-s) + bias + 32*(3-carry2)) >> 7 !!
                    # Columns of D_t (complemented!):
                    #   i+j=3 (wt 8): m3.bit_count() bits
                    #   i+j=4 (wt 16): (0^4, 1^3) = 2 bits (+ cs bit if cs&16)
                    #   i+j=5 (wt 32): a0, (1^4, 2^3) = 3 bits + ~carry2[0] = 4 bits!
                    #   i+j=6 (wt 64): a1, (2^4) = 2 bits + ~carry2[1] = 3 bits!
                    #   i+j=7 (wt 128): a2, (3^4) = 2 bits!
                    #   i+j=8 (wt 256): a3 = 1 bit!
                    #   i+j=9 (wt 512): a4 = 1 bit!
                    # WAIT A SECOND!! ONLY 7-8 XOR TERMS TOTAL IN THE ENTIRE FORWARD LIFT!!
                    print(f"    *** WHOA!! L=7 FORWARD LIFT USES ONLY A5 (5 BITS) -> ONLY {7 + m3.bit_count()} XOR TERMS TOTAL!! ***")

    # =========================================================================
    # 2. REVERSE RECOVER ON L=7: q >> 1 (= carry[1] + 2*q_hi) from A7 = M_new >> 5 (7 bits!) + s + L_out_top + c0!
    # =========================================================================
    print("\n=== 2. REVERSE RECOVER (C >> 1 = carry[1] + 2*q_hi) BIPOLAR FORMULA ON L=7 ===")
    # On L=7: C = (L_in + H) >> 7, so 128*C + L_out = L_in + H!
    # Actually 128*C + L_out - H = L_in in [0, 127], so:
    #   C = floor((H + 127 - L_out) / 128) ... wait: 128*C = H + L_in - L_out =>
    #   Wait: given c0 = C & 1, we want C >> 1 from (A7, s, L_out_top, c0)!
    #   Same trick as X_rec in o35_lift:
    #     C >> 1 = (ha_rev(s, A7) - L_out_top + 128*(1 - c0)) >> 8  iff
    #     128*C + L_out_top - 128 <= ha_rev(s, A7) <= 128*C + L_out_top + 127!!
    for k_bits in (6, 7):
        Ak = M_new >> (12 - k_bits)
        nA = 1 << k_bits
        for lbits in (1, 2, 3):
            mask_L = ((1 << lbits) - 1) << (7 - lbits)
            L_top = L_out & mask_L
            val = 128 * C + L_top
            lo_r = np.full((2, nA), -10**9, dtype=np.int64)
            hi_r = np.full((2, nA), 10**9, dtype=np.int64)
            act = np.zeros((2, nA), dtype=bool)
            for sv in (0, 1):
                for av in range(nA):
                    mask = (s == sv) & (Ak == av)
                    if np.any(mask):
                        act[sv, av] = True
                        lo_r[sv, av] = int(val[mask].max()) - 128
                        hi_r[sv, av] = int(val[mask].min()) + 127
            infeas = int(np.sum(act & (lo_r > hi_r)))
            print(f"  A{k_bits}_new ({k_bits}b) + s + L_top({lbits}b): infeas={infeas}")
            if infeas == 0 and k_bits == 7:
                # Test bipolar square on 7-bit A7_new (0..127)!
                # 128*C ≈ 4096 * (A7/128)^2 = A7^2 / 4!
                # Wait: A7^2 = 127*A7 - sum_{0<=i<j<7} (b_i^b_j)*2^(i+j).
                # So in units of 128*C (range 0..4096), multiply by 4: 512*C ≈ 508*A7 - 4*sum (b_i^b_j)*2^(i+j)!
                # Or directly in units of 128*C (divide by 4): 32*A7 - sum_{i+j>=2} (b_i^b_j)*2^(i+j-2)!
                av7 = np.arange(128, dtype=np.int64)
                b7 = [(av7 >> i) & 1 for i in range(7)]
                D7_base = np.zeros(128, dtype=np.int64)
                for i in range(7):
                    for j in range(i + 1, 7):
                        if i + j >= 6:  # wt >= 16!
                            D7_base += (b7[i] ^ b7[j]) << (i + j - 2)
                # Terms at i+j == 5 (wt 8): (0^5, 1^4, 2^3) = 3 terms!
                w5 = [(b7[0] ^ b7[5], "0^5"), (b7[1] ^ b7[4], "1^4"), (b7[2] ^ b7[3], "2^3")]
                s_cands = [
                    ("0-AND:+32*s", lambda sv: 32 * sv, 0, {5: 1}, 0),
                    ("0-AND:+48*s", lambda sv: 48 * sv, 0, {4: 1, 5: 1}, 0),
                    ("0-AND:+64*s", lambda sv: 64 * sv, 0, {6: 1}, 0),
                    ("0-AND:32*(b6^~s)+32*s", lambda sv: (2*sv - 1) * 32 * b7[6], 0, {5: 2}, -32),
                    ("0-AND:32*(b6^~s)+32*s+16*(b5^~s)+16*s", lambda sv: (2*sv - 1)*(32*b7[6] + 16*b7[5]), 0, {4: 2, 5: 2}, -48),
                    ("0-AND:16*(b6^~s)+16*s", lambda sv: (2*sv - 1) * 16 * b7[6], 0, {4: 2}, -16),
                ]
                hits = []
                for m5 in range(8):
                    D = D7_base + sum(w5[i][0] << 3 for i in range(3) if (m5 >> i) & 1)
                    n5 = m5.bit_count()
                    comp_wt = sum(1 << (i + j - 2) for i in range(7) for j in range(i + 1, 7) if i + j >= 6) + n5 * 8 + mask_L
                    for sname, sfn, c_ands, c_cols, c_off in s_cands:
                        for bias in range(-128, 129, 16):
                            bad = 0
                            for sv in (0, 1):
                                ha = 32 * av7 - D + sfn(sv) + bias
                                bad += int(np.sum(act[sv] & ((ha < lo_r[sv]) | (ha > hi_r[sv]))))
                            if bad == 0:
                                # Count exact compressor ANDs for cols 3..11 (q1 is bit 8 = 256!)
                                const_tot = bias - comp_wt + c_off
                                rem256 = const_tot % 256
                                cb = {
                                    3: n5 + c_cols.get(3, 0),
                                    4: 3 + (1 if lbits >= 3 else 0) + c_cols.get(4, 0),  # i+j=6: (0^6,1^5,2^4)
                                    5: 1 + 3 + (1 if lbits >= 2 else 0) + c_cols.get(5, 0),  # a0, i+j=7:(1^6,2^5,3^4)
                                    6: 1 + 2 + (1 if lbits >= 1 else 0) + c_cols.get(6, 0),  # a1, i+j=8:(2^6,3^5)
                                    7: 1 + 2 + 1,  # a2, i+j=9:(3^6,4^5), ~c0
                                    8: 1 + 1,      # a3, i+j=10:(4^6)
                                    9: 1 + 1,      # a4, i+j=11:(5^6)
                                    10: 1,         # a5
                                    11: 1,         # a6
                                }
                                min_c = 3 if (cb[3] > 0 or (rem256 & 8)) else 4
                                aq1, _ = exact_compressor_cost(cb, rem256, min_c, 7)
                                aall, _ = exact_compressor_cost(cb, rem256, min_c, 11)
                                hits.append((aall + c_ands, aq1 + c_ands, n5, sname, bias, rem256))
                                break
                hits.sort()
                if hits:
                    print(f"    *** [BOOM!!] L=7 lbits={lbits} ZERO-ERROR X_rec HITS ({len(hits)}): top 3 (full_ANDs, q1_ANDs, n5, sname, bias, rem256) ***")
                    for x in hits[:3]:
                        print("      ", x)


if __name__ == "__main__":
    main()
