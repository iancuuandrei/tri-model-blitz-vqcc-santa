# SPDX-License-Identifier: Apache-2.0
"""Probe 7+1 (L=7, carry[0] ONLY -> 5 CLEAN WIRES in LIFT, ZERO RECOVER!) and 6+1 (L=6):
  1. Check conflicts and bipolar AND count for C>>1 on T_old (A6_old, A7_old) AND BOTH-SIDES (A7, L_out, c0)!
  2. Check exact cost of 7+1 LIFT (Forward + Reverse) vs 7+2 (FIVE_delta + LIFT + RECOVER)!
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

from verify_full_domain_taps import load_front_db

def exact_compressor_cost(col_bits, const_rem, min_col, max_col):
    tot_ands = 0; carries = 0
    for p in range(min_col, max_col + 1):
        k = col_bits.get(p, 0) + carries
        cb = (const_rem >> p) & 1
        tot_ands += k // 2
        carries = (k + cb) // 2
    return tot_ands, carries

def check_conf(keys, vals, label):
    o = np.argsort(keys, kind="mergesort")
    ks, vs = keys[o], vals[o]
    c = int(np.sum((ks[1:] == ks[:-1]) & (vs[1:] != vs[:-1])))
    print(f"  {label}: conflicts={c}")

def main():
    db7 = load_front_db("j6_1")
    p7 = np.unique(db7["p"].astype(np.int64))
    H7 = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    T = p7 >> 7; L = p7 & 127
    h = H7[T + 4096]; C = (L + h) >> 7; L_out = (L + h) & 127; T_new = T + C
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T); Mn = np.where(T_new < 0, ~T_new, T_new)
    c0 = C & 1; ch = C >> 1

    print("=== L=7 (7+1 interface: ONLY c0 from FIVE -> 5 FREE WIRES IN LIFT!!) ===")
    A6o, A6n = M >> 6, Mn >> 6
    A7o, A7n = M >> 5, Mn >> 5
    for lb in (1, 2, 3):
        lt = L_out >> (7 - lb)
        check_conf((s << (7+lb)) | (A6o << (1+lb)) | (lt << 1) | c0, ch, f"FWD C>>1 on (s, A6_old, Ltop{lb}, c0)")
        check_conf((A6o << (1+lb)) | (lt << 1) | c0, ch, f"FWD C>>1 on (A6_old, Ltop{lb}, c0) [NO s]")
        check_conf((s << (8+lb)) | (A7o << (1+lb)) | (lt << 1) | c0, ch, f"FWD C>>1 on (s, A7_old, Ltop{lb}, c0)")
        check_conf(np.r_[(A7o<<(1+lb))|(lt<<1)|c0, (A7n<<(1+lb))|(lt<<1)|c0], np.r_[ch, ch], f"BOTH-SIDES C>>1 on (A7, Ltop{lb}, c0) [NO s]")
        check_conf(np.r_[(s<<(8+lb))|(A7o<<(1+lb))|(lt<<1)|c0, (s<<(8+lb))|(A7n<<(1+lb))|(lt<<1)|c0], np.r_[ch, ch], f"BOTH-SIDES C>>1 on (s, A7, Ltop{lb}, c0)")

    # Bipolar search on FWD A6_old (6 bits!) AND BOTH-SIDES A7 (7 bits, NO s!)!
    print("\n--- L=7 FWD A6_old bipolar search for C>>1 ---")
    av6 = np.arange(64, dtype=np.int64); b6 = [(av6 >> i) & 1 for i in range(6)]
    # A6^2 / 128 ~ C -> 64*C ~ (A6^2)/2 = 32*A6 - sum (b_j^b_k)*2^(j+k-1)!
    # Wait: 128*C + L_out = H + L_in -> 64*C + (L_out >> 1) ~ H/2 ~ (A6^2)/2!
    D6_hi = ((b6[4]^b6[5])<<8) + ((b6[3]^b6[5])<<7) + (((b6[2]^b6[5])+(b6[3]^b6[4]))<<6)
    w32_6 = [(b6[1]^b6[5], "1^5"), (b6[2]^b6[4], "2^4")]
    w16_6 = [(b6[0]^b6[5], "0^5"), (b6[1]^b6[4], "1^4"), (b6[2]^b6[3], "2^3")]
    hits6 = []
    for lbits in (1, 2, 3):
        mask_L = ((1 << lbits) - 1) << (7 - lbits)
        val = 64 * C + ((L_out & mask_L) >> 1)
        lo = np.full((2, 64), -10**9); hi = np.full((2, 64), 10**9); act = np.zeros((2, 64), dtype=bool)
        for sv in (0, 1):
            for av in range(64):
                m = (s == sv) & (A6o == av)
                if np.any(m):
                    act[sv, av] = True
                    lo[sv, av] = int(val[m].max()) - 64
                    hi[sv, av] = int(val[m].min()) + 63
        l_cols = {i - 1: 1 for i in range(7 - lbits, 7)}
        for m32 in range(4):
            n32 = m32.bit_count(); d32 = sum(w32_6[i][0] << 5 for i in range(2) if (m32 >> i) & 1)
            for m16 in range(8):
                n16 = m16.bit_count(); d16 = sum(w16_6[i][0] << 4 for i in range(3) if (m16 >> i) & 1)
                D = D6_hi + d32 + d16
                comp_wt = 512 + 32*n32 + 16*n16 + (mask_L >> 1)
                for cs in (0, -16, -32, 16, 32):
                    for bias in range(-64, 65, 8):
                        bad = 0
                        for sv in (0, 1):
                            ha = 32 * av6 - D + cs * sv + bias
                            bad += int(np.sum(act[sv] & ((ha < lo[sv]) | (ha > hi[sv]))))
                        if bad == 0:
                            const_tot = bias - comp_wt + (cs if cs < 0 else 0)
                            rem128 = const_tot % 128
                            cb = {4: n16 + l_cols.get(4, 0) + (1 if abs(cs)==16 else 0),
                                  5: 1 + n32 + l_cols.get(5, 0) + (1 if abs(cs)==32 else 0),
                                  6: 1 + 2 + 1,  # a1 + 2 pairs + ~c0
                                  7: 1 + 1, 8: 1 + 1, 9: 1, 10: 1}
                            min_c = 4 if (cb[4] > 0 or (rem128 & 16)) else 5
                            ac128, cout = exact_compressor_cost(cb, rem128, min_c, 6)
                            aall, _ = exact_compressor_cost(cb, rem128, min_c, 10)
                            hits6.append((ac128, aall, cout, lbits, m32, m16, cs, bias, const_tot, rem128))
                            break
    hits6.sort()
    print("  FWD A6_old top 6 (c128, all, cout, lbits, m32, m16, cs, bias, const, rem128):", hits6[:6])

    print("\n--- L=7 BOTH-SIDES A7 bipolar search for C>>1 (WORKS ON BOTH T_old AND T_new!!) ---")
    av7 = np.arange(128, dtype=np.int64); b7 = [(av7 >> i) & 1 for i in range(7)]
    D_hi7 = np.zeros(128, dtype=np.int64)
    for j in range(7):
        for k in range(j + 1, 7):
            if j + k >= 7:
                D_hi7 += (b7[j] ^ b7[k]) << (j + k - 2)
    w16_7 = [(b7[0]^b7[6], "0^6"), (b7[1]^b7[5], "1^5"), (b7[2]^b7[4], "2^4")]
    hits7b = []
    for lbits in (1, 2, 3):
        mask_L = ((1 << lbits) - 1) << (7 - lbits)
        val = 128 * C + (L_out & mask_L)
        lo = np.full((2, 128), -10**9); hi = np.full((2, 128), 10**9); act = np.zeros((2, 128), dtype=bool)
        for Ac in (A7o, A7n):
            for sv in (0, 1):
                for av in range(128):
                    m = (s == sv) & (Ac == av)
                    if np.any(m):
                        act[sv, av] = True
                        lo[sv, av] = max(lo[sv, av], int(val[m].max()) - 128)
                        hi[sv, av] = min(hi[sv, av], int(val[m].min()) + 127)
        l_cols = {i: 1 for i in range(7 - lbits, 7)}
        for m16 in range(8):
            n16 = m16.bit_count(); d16 = sum(w16_7[i][0] << 4 for i in range(3) if (m16 >> i) & 1)
            D = D_hi7 + d16
            comp_wt = (512 + 256 + 256 + 128 + 96) + 16*n16 + mask_L
            for cs in (0, -32, 32, 64, -64):
                for bias in range(-128, 129, 16):
                    bad = 0
                    for sv in (0, 1):
                        ha = 32 * av7 - D + cs * sv + bias
                        bad += int(np.sum(act[sv] & ((ha < lo[sv]) | (ha > hi[sv]))))
                    if bad == 0:
                        const_tot = bias - comp_wt + (cs if cs < 0 else 0)
                        rem256 = const_tot % 256
                        cb = {4: n16 + l_cols.get(4, 0),
                              5: 4 + l_cols.get(5, 0) + (1 if abs(cs)==32 else 0),
                              6: 3 + l_cols.get(6, 0) + (1 if abs(cs)==64 else 0),
                              7: 4, 8: 2, 9: 2, 10: 1, 11: 1}
                        min_c = 4 if (cb[4] > 0 or (rem256 & 16)) else 5
                        ac256, cout = exact_compressor_cost(cb, rem256, min_c, 7)
                        aall, _ = exact_compressor_cost(cb, rem256, min_c, 11)
                        hits7b.append((ac256, aall, cout, lbits, m16, cs, bias, const_tot, rem256))
                        break
    hits7b.sort()
    print("  BOTH-SIDES A7 top 6 (c256, all, cout, lbits, m16, cs, bias, const, rem256):", hits7b[:6])

if __name__ == "__main__":
    main()
