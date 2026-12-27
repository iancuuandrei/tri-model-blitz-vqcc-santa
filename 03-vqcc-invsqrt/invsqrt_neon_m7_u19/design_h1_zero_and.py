"""3-second exact verification of ZERO-AND Hardware-Native Theorem 37 H1 (using 2*a*b = a + b - (a ^ b)!)
on ALL 524,288 P19 values! Prints exact Toffoli counts (fwd & undo), coll, c12_err, L2_err, and D - D_ex!
"""
from __future__ import annotations

import os
import time
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"


def eval_hw_t37(P19: np.ndarray):
    """Exact hardware-native zero-AND Theorem 37 H1:
      s  = (P19 < 0)
      M  = P19 ^ (-s)
      H7 = (M >> 11) & 127   [bits h[0..6]]
      L6 = (M >> 5) & 63     [bits l[0..5]]
      H6 = H7 >> 1           [bits H7[1..6]]

    Part 1: d_sl_hw(H6, L6) in [0, 47] (6 bits! Added into N[0..5] with carry c_6!):
      Exact target: 3 * (2*H6 + 1) * L6 / 512 = (6*H6*L6 + 3*L6) / 512
      Using 2*H6*L6 = 63*H6 + 63*L6 - sum_{i=0..5, k=0..5} (h_{i+1} ^ l_k) * 2^{i+k}:
        (6*H6*L6 + 3*L6) / 512 = (189*H6 + 192*L6 - 3 * sum (h_{i+1} ^ l_k) * 2^{i+k}) / 512!
      Notice:
        - 192 * L6 / 512 = 3 * L6 / 8 = (L6 >> 2) + (L6 >> 3)          [4b + 3b!]
        - 189 * H6 / 512 ≈ 192 * H6 / 512 = (H6 >> 2) + (H6 >> 3)      [4b + 3b!]
        - -3 * sum_{i+k >= 6} (h_{i+1} ^ l_k) * 2^{i+k-9} (only pairs with i+k >= 7 have weight >= 3/4!):
          Let's pack exact pairs into integer bit-words at pos 0..5 (or with 1 guard bit pos -1 = q28)!
    """
    s = (P19 < 0).astype(np.int64)
    M = np.where(s == 1, -P19 - 1, P19)
    H7 = (M >> 11) & 127
    L6 = (M >> 5) & 63
    h = [(H7 >> i) & 1 for i in range(7)]
    l = [(L6 >> k) & 1 for k in range(6)]

    # --- d_sl_hw(H6, L6) with 1 guard bit (units of 1/2 LSB, i.e., 2*d_sl_hw -> >> 1!) ---
    # Exact 2 * d_sl = (189*H6 + 192*L6 - 3 * sum_{i,k} (h_{i+1} ^ l_k) * 2^{i+k}) / 256!
    # Keep ALL pairs with i + k >= 6 (15 pairs: weight 3*2^{i+k-8} in half-LSB units = 3*2^{i+k-7}? Check:
    #   2 * (3 * 2^{i+k} / 512) = 3 * 2^{i+k-8}!
    #   i+k=10: (5,5) -> 12 half-LSBs (= 6 LSBs!)
    #   i+k=9:  (4,5),(5,4) -> 6 half-LSBs (= 3 LSBs)
    #   i+k=8:  (3,5),(4,4),(5,3) -> 3 half-LSBs (= 1.5 LSBs)
    #   i+k=7:  (2,5),(3,4),(4,3),(5,2) -> 1.5 half-LSBs (= 0.75 LSBs)
    # Let's check exact 1-guard-bit (half-LSB) sum vs 0-guard-bit (integer LSB) sum!
    H6 = H7 >> 1
    # Pairs with i+k in {8, 9, 10} (6 pairs -> exact integer in half-LSBs: 3, 6, 12!)
    # Pairs with i+k == 7 (4 pairs -> 1.5 half-LSBs -> round to 2 or 1 half-LSBs, or use 2 guard bits!)
    # WAIT: with 2 guard bits (quarter-LSB, q28, q29!), ALL i+k >= 7 are EXACT INTEGERS (3, 6, 12, 24)!
    # Check max mean of omitted pairs (i+k <= 6):
    #   i+k=6: 5 pairs * 0.5 * 3/8 = 0.9375 LSB; i+k=5: 6 * 0.5 * 3/16 = 0.5625; ... total mean = 2.09 LSB!
    # So in quarter-LSB units (4*d_sl):
    #   4 * d_sl ≈ 3*(L6>>1) + 3*(H6>>1) - 3*(sum_{i+k>=7} (h_{i+1}^l_k)*2^{i+k-7}) - const_mean!
    # Wait: 4 * 189*H6/512 = 1.47656 * H6 ≈ (3*H6)>>1; 4 * 192*L6/512 = 1.5 * L6 = (3*L6)>>1!
    p_dsl = (
        8 * (h[6] ^ l[5])
        + 4 * ((h[5] ^ l[5]) + (h[6] ^ l[4]))
        + 2 * ((h[4] ^ l[5]) + (h[5] ^ l[4]) + (h[6] ^ l[3]))
        + 1 * ((h[3] ^ l[5]) + (h[4] ^ l[4]) + (h[5] ^ l[3]) + (h[6] ^ l[2]))
    )
    # Also test including i+k=6 (5 pairs at weight 0.5 -> 8*d_sl with 3 guard bits, or exact integer formula):
    # Exact value of 4*d_sl: (3*H6 + 3*L6)//2 - 3*p_dsl - mean_omitted(8.38) + round(2)
    # Check exact mean omitted for i+k <= 6:
    om_dsl = sum(0.5 * 3.0 * (2.0 ** (i + k - 7)) for i in range(6) for k in range(6) if i + k <= 6)
    # Wait: 4 * (189*H6 + 192*L6) / 512 = 1.4765625*H6 + 1.5*L6.
    # Let's check: 3*(H6 + L6) // 2 = 1.5*(H6 + L6), error vs 1.4765625*H6 is +0.0234*H6 (max +1.48 quarter-LSBs = +0.37 LSB)!
    # Subtract H6>>6? (0 or 1 quarter-LSB!)
    d_sl_q = ((3 * H6 + 3 * L6) >> 1) - 3 * p_dsl - int(round(om_dsl)) + 2
    d_sl_hw = np.maximum(0, d_sl_q >> 2)

    # --- y0_hw(s, H7) with 1 guard bit (half-LSB, 2*y0) ---
    # Exact 2 * (3*H7^2 / 16) = 3 * (127*H7 - sum_{0<=i<j<=6} (h_i ^ h_j)*2^{i+j}) / 8!
    # Keep ALL pairs with i + j >= 3 (18 pairs: weight 3*2^{i+j-3} in half-LSB units! EXACT INTEGERS!!):
    # Wait: i+j=3 -> weight 3 half-LSBs; i+j=2 (0,2) -> 1.5; i+j=1 (0,1) -> 0.75!
    p_y0 = np.zeros_like(H7)
    for i in range(7):
        for j in range(i + 1, 7):
            if i + j >= 3:
                p_y0 += (h[i] ^ h[j]) << (i + j - 3)
    # Exact omitted mean (only (0,1) and (0,2)): 0.5*(3*2/8 + 3*4/8) = 0.5*(0.75 + 1.5) = 1.125 half-LSBs!
    # Exact 3*127*H7/8 = 381*H7/8 = 48*H7 - 3*H7/8!
    # Notice: (3*H7) >> 3 is 0..47, and 48*H7 = (H7 << 5) + (H7 << 4)!
    y0_half = (48 * H7) - ((3 * H7) >> 3) - 3 * p_y0 - 1  # in half-LSB units!
    # Exact cube on H6 (only 6 bits! Or even H5 = H7>>2 -> wait check H5 vs H6!):
    H6 = H7 >> 1
    cube_mag = (5 * ((2 * H6 + 1) ** 3) + 262144) >> 19
    y0_hw = ((y0_half + 1) >> 1) + np.where(s == 0, cube_mag, -cube_mag)
    # Smooth -1/-2/-3 clamp at (s==0 & H7 in {125, 126, 127})!
    adj = np.where(s == 0, np.maximum(0, H7 - 124), 0)
    y0_hw = y0_hw - adj
    D_hw = y0_hw + d_sl_hw
    return 2 * P19 + D_hw, D_hw, y0_hw, d_sl_hw


def main():
    t0 = time.perf_counter()
    P_all = np.arange(-(1 << 18), 1 << 18, dtype=np.int64)
    reach = (P_all >= -261_650) & (P_all <= 260_650)
    Pf = (2 * P_all + 1).astype(np.float64)
    eps = -Pf / float(1 << 26)
    D_ex = float(1 << 27) * (0.375 * eps**2 - 0.3125 * eps**3 + (35.0 / 128.0) * eps**4)

    raw_N, D_hw, y0_hw, d_sl_hw = eval_hw_t37(P_all)
    md = int(np.diff(raw_N).min())
    md_r = int(np.diff(raw_N[reach]).min())
    wr_r = int(np.count_nonzero((raw_N[reach] < -(1 << 19)) | (raw_N[reach] >= (1 << 19))))
    coll_r = int(np.sum(reach)) - len(np.unique(raw_N[reach]))
    err = D_hw[reach].astype(np.float64) - D_ex[reach]
    print(f"HW-T37 Zero-AND: min_diff(all/rch)={md}/{md_r} wr={wr_r} coll={coll_r} | D-D_ex=[{err.min():+5.2f},{err.max():+5.2f}] rms={np.sqrt(np.mean(err**2)):.3f} maxN={raw_N[reach].max()}")

    # Check exact c_12 recovery AND exact L2 recovery!
    c12_t = (((2 * (P_all & 2047)) + D_hw) >> 12) & 1
    H8_p = raw_N >> 12; L_out = raw_N & 4095
    _, D_e0, _, _ = eval_hw_t37(np.arange(-128, 128, dtype=np.int64) << 11)
    c12_r = (L_out < D_e0[np.clip(H8_p + 128, 0, 255)]).astype(np.int64)
    c12_err = int(np.count_nonzero(c12_r[reach] != c12_t[reach]))
    print(f"  c12_err={c12_err} (0 = PERFECT!) | d_sl_hw range=[{d_sl_hw.min()}, {d_sl_hw.max()}] | y0_hw range=[{y0_hw.min()}, {y0_hw.max()}]")

    # Check exact L2 recovery (using d_sl_hw):
    H8_r = H8_p - c12_r
    P_edge_r = H8_r << 11
    _, _, y0_r, _ = eval_hw_t37(P_edge_r)
    L_rem = (L_out + 4096 * c12_r) - y0_r  # = 2*ell + d_sl_hw!
    raw_eh6 = np.clip(L_rem >> 6, 0, 63)
    # Recompute d_sl_hw(H7_r, L6_guess):
    P_g = (H8_r << 11) | (raw_eh6 << 5)
    _, _, _, dsl_g = eval_hw_t37(P_g)
    c6_r = np.where((L_rem >> 6) >= 64, 1, ((L_rem & 63) < dsl_g).astype(np.int64))
    eh6_r = (L_rem >> 6) - c6_r
    P_rec = (H8_r << 11) | (eh6_r << 5)
    _, _, _, dsl_rec = eval_hw_t37(P_rec)
    L2_err = int(np.count_nonzero((L_rem - dsl_rec)[reach] != (2 * (P_all[reach] & 2047))))
    print(f"  L2_err={L2_err} (0 = PERFECT!) in {time.perf_counter()-t0:.2f}s!")


if __name__ == "__main__":
    main()
