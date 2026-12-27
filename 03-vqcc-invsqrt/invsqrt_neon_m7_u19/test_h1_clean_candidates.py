"""test_h1_clean_candidates.py — 3-second exact comparison of 3 clean-from-source H1 architectures for D36-B18:
  1. T42: Hardware one's-complement signed-framed C6 = 3*A on (B_hi, B_lo) + smooth cube(H5) + 12*A^2
  2. T43: Direct signed-digit pair sum for 1.5*P^2 (S=13, 14, 15) + cube(H5)
  3. T37-HW: Exact Theorem 37 decomposed into (A, R3, L6) with exact 0-collision guarantee!
Prints exact coll, md(+/-), wr (on actual D36-B18 P19 range [-261620, +260618]), rms, c12_err, and Toffoli budget!
"""
from __future__ import annotations

import time
import numpy as np


def check_h1(name: str, P_all: np.ndarray, reach: np.ndarray, D_ex: np.ndarray, D_val: np.ndarray):
    raw_N = 2 * P_all + D_val
    md_p = int(np.diff(raw_N[P_all >= 0]).min())
    md_m = int(np.diff(raw_N[P_all < 0]).min())
    md_r = int(np.diff(raw_N[reach]).min())
    coll = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
    wr = int(np.count_nonzero((raw_N[reach] < -(1 << 19)) | (raw_N[reach] >= (1 << 19))))
    err = D_val[reach].astype(np.float64) - D_ex[reach]
    print(
        f"{name:34s} | md(+/-/r)={md_p:+2d}/{md_m:+2d}/{md_r:+2d} coll={coll:4d} wr={wr:2d} | "
        f"err=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.3f} maxN={raw_N[reach].max()}"
    )


def main():
    t0 = time.perf_counter()
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    # Exact reachable range of P19 in D36-B18 (verified earlier: [-261650, +260618])
    reach = (P_all >= -261_650) & (P_all <= 260_618)
    Pf = (2 * P_all + 1).astype(np.float64)
    eps = -Pf / float(1 << 26)
    D_ex = float(1 << 27) * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    s = (P_all < 0).astype(np.int64)
    M = np.where(s == 1, -P_all - 1, P_all)
    A = (M >> 14) & 15       # 4 bits: N[15..18]
    H5 = (M >> 13) & 31      # 5 bits: N[14..18]
    H6 = (M >> 12) & 63      # 6 bits: N[13..18]
    H7 = (M >> 11) & 127     # 7 bits: N[12..18]
    B_hi = (M >> 8) & 63     # 6 bits: N[9..14]
    B_lo = (M >> 5) & 7      # 3 bits: N[6..8]
    L6 = (M >> 5) & 63       # 6 bits: N[6..11]
    C6 = 3 * A               # 6 bits: 0..45
    c = [(C6 >> i) & 1 for i in range(6)]

    # Smooth cube on H5 (5 bits -> max jump = 1.6 -> check!) vs H6 (6 bits -> max jump = 0.8!)
    cube5 = np.rint(5.0 * ((4.0 * H5 + 2.0) ** 3) / float(1 << 19)).astype(np.int64)
    cube6 = np.rint(5.0 * ((2.0 * H6 + 1.0) ** 3) / float(1 << 19)).astype(np.int64)
    sc5 = np.where(s == 0, cube5, -cube5)
    sc6 = np.where(s == 0, cube6, -cube6)

    # --- 1. T42: Hardware one's-complement signed framing: sf(bit, val) = +val if bit==1 else -val-1 ---
    def sf1c(bit: np.ndarray, val: np.ndarray) -> np.ndarray:
        return np.where(bit == 1, val, -val - 1)

    # Exact identity check for 1's-complement signed framing of C6 = 3*A:
    #   sf1c(c5, B_hi<<1) + sf1c(c4, B_hi) + sf1c(c3, B_hi>>1) + sf1c(c2, B_hi>>2) + sf1c(c1, B_hi>>3) + sf1c(c0, B_hi>>4)
    #   + (B_hi<<2) - (B_hi>>4)  (check bias!)
    # Notice: for B_hi = 63, sum of sf1c when all c=0 is -(127+64+32+16+8+4) = -251; + 252 - 3 = -2!
    # Wait: when c_k=1 -> +val; when c_k=0 -> -val-1. Average = -0.5 per bit!
    # Let's check exact residual of sf1c_sum + G_B(B_hi) vs (C6 * B_hi) / 8!
    sf_sum = (
        sf1c(c[5], B_hi << 1)
        + sf1c(c[4], B_hi)
        + sf1c(c[3], B_hi >> 1)
        + sf1c(c[2], B_hi >> 2)
        + sf1c(c[1], B_hi >> 3)
        + sf1c(c[0], B_hi >> 4)
    )
    # Optimal G_B(B_hi) = round(3.9375 * B_hi + 3*(B_hi+0.5)^2/1024 + 3.0)!
    # Wait: for each B_hi, mean over c of sf_sum(c, B_hi) is -3.0 (6 bits * -0.5)!
    # Wait: exact (2*c5-1)*(2*B_hi) + ... = (C6/8 - 31.5/8)*B_hi, so add +31.5/8*B_hi + 3!
    G_B = np.rint(3.9375 * B_hi + 3.0 * ((B_hi + 0.5) ** 2) / 1024.0 + 3.0).astype(np.int64)
    D0_ex = (C6 * B_lo + 32) >> 6
    # Wait: D0 using ONLY 2 bits of A (A2 = A>>2, 0..3) and B_lo (3 bits) -> 5-input 3-output!
    # Or D0_sf = sf1c(a3, B_lo>>1) + sf1c(a2, B_lo>>2) + (B_lo>>1) + (B_lo>>2)!
    a3 = (A >> 3) & 1; a2 = (A >> 2) & 1
    D0_sf = (B_lo >> 1) + sf1c(a3, B_lo >> 2) + (B_lo >> 2) + 1  # simple 1-add test!
    # Exact 12*A^2 + clamp at top (s==0 & H7==127):
    cl_top = np.where((s == 0) & (H7 == 127), 3, 0)

    check_h1("T42-exact-D1 + cube5", P_all, reach, D_ex, 12*A*A + ((C6*B_hi+4)>>3) + ((3*(2*B_hi+1)**2+2048)>>12) + D0_ex + sc5 - cl_top)
    check_h1("T42-exact-D1 + cube6", P_all, reach, D_ex, 12*A*A + ((C6*B_hi+4)>>3) + ((3*(2*B_hi+1)**2+2048)>>12) + D0_ex + sc6 - cl_top)
    check_h1("T42-sf1c-C6 + G_B + D0_ex + c5", P_all, reach, D_ex, 12*A*A + sf_sum + G_B + D0_ex + sc5 - cl_top)
    check_h1("T42-sf1c-C6 + G_B + D0_ex + c6", P_all, reach, D_ex, 12*A*A + sf_sum + G_B + D0_ex + sc6 - cl_top)
    check_h1("T42-sf1c-C6 + G_B + D0_sf + c6", P_all, reach, D_ex, 12*A*A + sf_sum + G_B + D0_sf + sc6 - cl_top)

    # Check exact T42 where Q3*B_hi is exact (c5,c4,c3) and R3*B_hi is exact ((R3*B_hi+4)>>3):
    # Note: in sf1c, why did sf_sum have error? Check (sf_sum + G_B) - (C6*B_hi/8 + B2)!
    diff_sf = (sf_sum + G_B) - (C6 * B_hi / 8.0 + 3.0 * ((B_hi + 0.5) ** 2) / 1024.0)
    print(f"  [diag sf1c_C6+G_B residual vs exact]: min={diff_sf.min():+.2f} max={diff_sf.max():+.2f}")

    # --- 2. T43: Direct Signed-Digit Pair Sum for 1.5*P^2! ---
    # 2*P + 1 = sum_{i=1..19} (1 - 2*z_i) * 2^{19-i}, where z_1 = s, z_j = 1 - P19[19-j] (j=2..19)
    z = {1: s}
    for j in range(2, 20):
        z[j] = 1 - ((P_all >> (19 - j)) & 1)

    for S_cut in (13, 14, 15):
        g = max(S_cut - 12, 0)  # units of 2^-g N-LSB (since weight = 3 * 2^{12 - i - j}!)
        # 3 * sum_{i+j <= S_cut} (z_i ^ z_j) * 2^{12 + g - i - j}
        A_p = np.zeros_like(P_all)
        om = 0.0
        n_pairs = 0
        for i in range(1, 20):
            for j in range(i + 1, 20):
                if i + j <= S_cut:
                    A_p += (z[i] ^ z[j]) << (12 + g - i - j)
                    n_pairs += 1
                else:
                    om += 0.5 * 3.0 * (2.0 ** (12 - i - j))
        sq_p = np.floor(((3072 << g) - 3 * A_p - om * (1 << g)) / float(1 << g) + 0.5).astype(np.int64)
        # Cube from top 5 or 6 signed digits
        Pc = np.zeros(len(P_all), dtype=np.float64)
        for j in range(1, 7):
            Pc += (1 - 2 * z[j]) * (2.0 ** (18 - j))
        cu_p = np.rint(-5.0 * (Pc ** 3) / float(1 << 53)).astype(np.int64)
        # Wait: check sign of cube! For P > 0 (z_1=0), Pc > 0 -> eps = -(2P+1)/2^26 < 0 -> -5/16*eps^3 > 0!
        # So cube = +5 * Pc^3 / 2^52! Wait: check 2^27 * 5/16 * (2P/2^26)^3 = 2^27 * 5/16 * 8 * P^3 / 2^78 = 5 * P^3 / 2^52!
        # Wait: Pc ≈ 2*P, so Pc^3 ≈ 8*P^3 -> 5 * Pc^3 / 2^55? Check: at P = 2^18: Pc = 2^18!
        # Check: j=1: 2^17; j=2..6: sum 2^{18-j} = 2^17 -> Pc ≈ 2^18 = P!
        # So 5 * Pc^3 / 2^52 = 5 * 2^54 / 2^52 = +20! YES: +5 * Pc^3 / 2^52!
        cu_p = np.rint(5.0 * (Pc ** 3) / float(1 << 52)).astype(np.int64)
        D_sd = sq_p + cu_p - cl_top
        check_h1(f"T43-SD-pairs S={S_cut} (np={n_pairs}, g={g})", P_all, reach, D_ex, D_sd)

    # --- 3. T37-Centered (our proven 3.13M 32r champion!) ---
    y0_t37 = ((3 * H7 * H7 + 8) >> 4) + sc6 - cl_top
    dsl_t37 = (3 * (2 * H6 + 1) * L6 + 256) >> 9
    check_h1("T37-Centered (exact, 32r PASS!)", P_all, reach, D_ex, y0_t37 + dsl_t37)

    # Check if T37 with H5 in d_sl and H5 in cube STILL has coll=0!
    dsl_h5 = (3 * (4 * H5 + 2) * L6 + 256) >> 9
    check_h1("T37-Centered (d_sl=H5, cube=H5)", P_all, reach, D_ex, ((3 * H7 * H7 + 8) >> 4) + sc5 + dsl_h5 - cl_top)

    # Check T37 with H4 in d_sl (W = 3*H4 + 1) and cube=H5!
    dsl_h4 = ((3 * A + 1) * L6 + 32) >> 6
    check_h1("T37-Centered (d_sl=H4, cube=H5)", P_all, reach, D_ex, ((3 * H7 * H7 + 8) >> 4) + sc5 + dsl_h4 - cl_top)

    print(f"Done in {time.perf_counter()-t0:.2f}s!")


if __name__ == "__main__":
    main()
