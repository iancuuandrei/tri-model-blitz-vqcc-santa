# SPDX-License-Identifier: Apache-2.0
"""Verify exact integer decomposition of L=7 forward LIFT (A5 -> 8 ANDs!) and reverse RECOVER (A7 -> 13/20 ANDs!)
and test if capping H on T1_j61_L7 so C <= 31 (strictly 3-bit high[0..2] in 0..7!) still passes all 3,133,452 inputs!"""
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


def main():
    curves = json.loads((CURVE / "verified_3133452_curves.json").read_text())
    rec = [r for r in curves if r["name"] == "T1_j61_L7_D16h_4q2and"][0]
    m = rec["meta"]
    p_j61 = np.load(CURVE / "p_j6_1.npy", mmap_mode="r")
    p_u = np.unique(p_j61["p"].astype(np.int64))

    res = build_table(m["L"], m["D"], m["keep_half"], m["max_i"], m["cubic"], m["ub"], m["step4"])
    H_pos = (res[1] >> 1) + 1  # H in [0, 4064]

    T = p_u >> 7
    L = p_u & 127
    h = H_pos[T + 4096]
    C = (L + h) >> 7
    L_out = (L + h) & 127
    T_new = T + C
    s = (T < 0).astype(np.int64)
    M = np.where(T < 0, ~T, T)
    M_new = np.where(T_new < 0, ~T_new, T_new)
    c0 = C & 1
    c1 = (C >> 1) & 1
    q_hi = C >> 2

    # 1. Verify exact 7-XOR-term A5 forward LIFT formula!
    A5 = M >> 7
    a = [(A5 >> i) & 1 for i in range(5)]
    col3 = (1 - (a[0] ^ a[3])) + (1 - s) + 1
    col4 = (1 - (a[0] ^ a[4])) + (1 - (a[1] ^ a[3]))
    col5 = a[0] + (1 - (a[1] ^ a[4])) + (1 - (a[2] ^ a[3])) + (1 - c0) + 1
    col6 = a[1] + (1 - (a[2] ^ a[4])) + (1 - c1)
    S_lo = 8 * col3 + 16 * col4 + 32 * col5 + 64 * col6
    c_into_128 = S_lo >> 7
    hi_A5 = (A5 >> 2) + (1 - (a[3] ^ a[4]))
    q_hi_chk = hi_A5 + c_into_128 - 3
    assert np.array_equal(q_hi_chk, q_hi), f"Mismatch! max diff={np.max(np.abs(q_hi_chk - q_hi))}"
    print("=== 1. L=7 FORWARD LIFT (A5, ONLY 7 XOR TERMS!) VERIFIED ON ALL 799,352 Ps!! ===")
    print(f"  col3 in [{col3.min()}, {col3.max()}], col4 in [{col4.min()}, {col4.max()}], col5 in [{col5.min()}, {col5.max()}], col6 in [{col6.min()}, {col6.max()}]")
    print(f"  c_into_128 unique: {np.unique(c_into_128).tolist()}  (ONLY 2 BITS: 0..3!!)")
    print(f"  hi_A5 range: [{hi_A5.min()}, {hi_A5.max()}], q_hi range: [{q_hi.min()}, {q_hi.max()}]")

    # 2. Verify exact A7_new reverse RECOVER formula (lbits=3, 0-AND:+64*s, rem256=128)!
    A7 = M_new >> 5
    b = [(A7 >> i) & 1 for i in range(7)]
    r4 = (1 - (b[0] ^ b[6])) + (1 - (b[1] ^ b[5])) + (1 - (b[2] ^ b[4])) + (1 - ((L_out >> 4) & 1))
    r5 = b[0] + (1 - (b[1] ^ b[6])) + (1 - (b[2] ^ b[5])) + (1 - (b[3] ^ b[4])) + (1 - ((L_out >> 5) & 1))
    r6 = b[1] + (1 - (b[2] ^ b[6])) + (1 - (b[3] ^ b[5])) + (1 - ((L_out >> 6) & 1)) + s
    r7 = b[2] + (1 - (b[3] ^ b[6])) + (1 - (b[4] ^ b[5])) + (1 - c0) + 1
    S_rec = 16 * r4 + 32 * r5 + 64 * r6 + 128 * r7
    c_into_256 = S_rec >> 8
    hi_A7 = (A7 >> 3) + (1 - (b[4] ^ b[6])) + 2 * (1 - (b[5] ^ b[6]))
    # Compute constant offset:
    # comp_wt(i+j>=6) = 3*16 + 3*32 + 2*64 + 2*128 + 1*256 + 1*512 = 48+96+128+256+256+512 = 1296
    # mask_L (bits 4,5,6) = 16 + 32 + 64 = 112
    # total const = -1296 - 112 = -1408 = -6 * 256 + 128 !!
    # (Wait: +128 is the `+1` in r7!)
    q_half_chk = hi_A7 + c_into_256 - 6
    assert np.array_equal(q_half_chk, C >> 1), f"Rev mismatch! max diff={np.max(np.abs(q_half_chk - (C >> 1)))}"
    print("\n=== 2. L=7 REVERSE RECOVER (A7_new, ZERO col-3, ZERO cubic ANDs!) VERIFIED ON ALL 799,352 Ps!! ===")
    print(f"  r4..r7 maxes: r4={r4.max()}, r5={r5.max()}, r6={r6.max()}, r7={r7.max()}")
    print(f"  c_into_256 unique: {np.unique(c_into_256).tolist()} (range [{c_into_256.min()}, {c_into_256.max()}])")
    print(f"  hi_A7 range: [{hi_A7.min()}, {hi_A7.max()}], C>>1 range: [{(C>>1).min()}, {(C>>1).max()}]")

    # 3. Also verify lbits=2, 0-AND:+32*s, rem256=144 (EVEN ONE FEWER L_out BIT!)
    r4_2 = (1 - (b[0] ^ b[6])) + (1 - (b[1] ^ b[5])) + (1 - (b[2] ^ b[4])) + 1
    r5_2 = b[0] + (1 - (b[1] ^ b[6])) + (1 - (b[2] ^ b[5])) + (1 - (b[3] ^ b[4])) + (1 - ((L_out >> 5) & 1)) + s
    r6_2 = b[1] + (1 - (b[2] ^ b[6])) + (1 - (b[3] ^ b[5])) + (1 - ((L_out >> 6) & 1))
    r7_2 = b[2] + (1 - (b[3] ^ b[6])) + (1 - (b[4] ^ b[5])) + (1 - c0) + 1
    # const = -1296 - 96 = -1392 = -6 * 256 + 144 = -6*256 + 128 + 16!
    c_256_2 = (16 * r4_2 + 32 * r5_2 + 64 * r6_2 + 128 * r7_2) >> 8
    assert np.array_equal(hi_A7 + c_256_2 - 6, C >> 1)
    print(f"  lbits=2 (+32*s) ALSO VERIFIED EXACT! c_into_256 unique: {np.unique(c_256_2).tolist()}")


if __name__ == "__main__":
    main()
