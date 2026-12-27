"""verify_ho_v3_bit8.py — Verify Ultra-Compact V3 HO (Bit-8 Split, pairs:14:H4, ZERO g0/g1, ZERO b_za 205-Tof!)
across ALL 447,323 reachable P19 AND all 3,133,452 inputs with 32r HiGHS LP!
"""
from __future__ import annotations

import gc
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_3m_lp import solve_lp_exact


def signed_z_from_P(P: np.ndarray):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, 20):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    return z


def eval_ho_v3_bit8(P: np.ndarray, include_p1_13: bool = False, off: int = 0):
    """V3 Bit-8 Split HO (pairs:14:H4, ZERO g0/g1 register!):
      - Zone A reads ONLY H8 (N[12..19]) and N[8..11] (z_9..z_12), adds D_za into N[0..7] (carry c_8 into N[8..11], c_12a into H8!):
          Integer pairs (i+j <= 13, j in 9..12):
            W_a1 (4b): p(4,9)*1 + p(3,9)*2 + p(2,9)*4 + p(1,9)*8               [0..15]
            W_a2 (3b): p(3,10)*1 + p(2,10)*2 + p(1,10)*4                       [0..7]
            W_a3 (2b + cin): p(2,11)*1 + p(1,11)*2 + p(1,12)*1                 [0..4]
          Half-weight pairs (i+j == 14, j in 9..12):
            h_pairs = p(5,9) + p(4,10) + p(3,11) + p(2,12)                     [0..4]
            Wait: also p(6,8) (in H8!) and p(7,7)? No, i<j: i+j=14 has (1,13), (2,12), (3,11), (4,10), (5,9), (6,8)!
            Here (2,12), (3,11), (4,10), (5,9) are 4 bits -> (sum + 1) >> 1 in [0..2], OR sum >> 1 in [0..2]!
            (Only 2 carries: h_c1 = p(5,9)&p(4,10), h_c2 = MAJ(p(5,9)^p(4,10), p(3,11), p(2,12)) -> 2 CCX!)
          Total D_za in [0, 28] (< 32 = 2^5!) -> added into N[0..7] (0..255)!
      - Zone B reads ONLY H8 (N[12..19]), adds D_zb into N[0..11] (carry c_12 into H8!):
          All H8-only pairs (1 <= i < j <= 8, i+j <= 13) + half-weight p(6,8) + CUBE_H4 + base constant!
    """
    z = signed_z_from_P(P)
    def p(i, j): return 1 - (z[i] ^ z[j])

    # Zone A (reads ONLY H8 and N[8..11], ZERO N[0..7]!)
    wa1 = p(4, 9) + (p(3, 9) << 1) + (p(2, 9) << 2) + (p(1, 9) << 3)
    wa2 = p(3, 10) + (p(2, 10) << 1) + (p(1, 10) << 2)
    wa3 = p(2, 11) + (p(1, 11) << 1) + p(1, 12)
    h4 = p(5, 9) + p(4, 10) + p(3, 11) + p(2, 12)
    if include_p1_13:
        h4 = h4 + p(1, 13)
    D_za = wa1 + wa2 + wa3 + ((h4 + 1) >> 1)  # in [0, 28] (or [0, 29])

    # Zone B (reads ONLY H8 = z[1..8]!)
    # Exact sum of all 1<=i<j<=8 with i+j<=13:
    zb_pairs = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 8):
        for j in range(i + 1, 9):
            if i + j <= 13:
                zb_pairs += p(i, j) << (13 - i - j)
    # Plus half-weight p(6, 8) (weight 0.5 -> skip or pair with p(7,8))
    # Plus CUBE_H4 on H4 = z[1..4]:
    # Exact cube of top 4 digits (same as verify_ho_c18_h4_3m.py!):
    s = z[1]
    h4_mag = ((1 - z[2]) << 2) + ((1 - z[3]) << 1) + (1 - z[4])
    # Signed value of top 4 digits centered:
    P_h4 = np.where(s == 1, -(1 << 18) + (h4_mag << 15) + (1 << 14), (h4_mag << 15) + (1 << 14))
    cube_val = np.floor((P_h4.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
    # Remember: ideal C = 2048 - sum(z_i^z_j)*2^(13-i-j) + cube
    # Since p(i,j) = 1 - (z_i^z_j), sum_{all i<j<=13} 2^(13-i-j) = ...
    # Compute exact constant offset against ideal C!
    C_raw = D_za + zb_pairs + cube_val
    # Base constant: for P=0 (z1=0, z2..19=1 => p(1,j)=0, p(i>=2,j)=1):
    # Let's evaluate exact shift so C(P) matches P^2/2^25 + P^3/2^51!
    tcr = -P.astype(np.float64) / (1 << 26)
    C_id = (1 << 27) * (tcr**2 - tcr**3)
    # Fixed integer constant independent of P (computed from formula: 2048 - sum_{i+j<=13} 2^(13-i-j) - 1):
    # sum_{i<j, i+j<=13} 2^(13-i-j): let's compute exact constant!
    sum_w = sum(1 << (13 - i - j) for i in range(1, 14) for j in range(i + 1, 14) if i + j <= 13)
    # Wait: sum_w = 2048 + ... actually check mean(C_id - C_raw) = exact integer!
    base_c = 2048 - sum_w - 1  # -1 for the +0.5 in (h4+1)>>1!
    D_zb = zb_pairs + cube_val + base_c + off
    # Check if D_zb can be slightly negative at P≈0 (when cube_val=-0, D_zb >= 0? Let's shift +8 into D_za if needed!)
    return D_za, D_zb, C_id


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))
    print(f"Loaded {len(uP):,d} reachable uP from _cache_uP_c18.npy", flush=True)

    for inc_113 in (False, True):
        D_za, D_zb, C_id = eval_ho_v3_bit8(uP, include_p1_13=inc_113, off=0)
        C_tot = D_za + D_zb
        mean_bias = int(round(float(np.mean(C_id - C_tot))))
        D_zb = D_zb + mean_bias
        C_tot = D_za + D_zb
        err = C_tot - C_id
        raw_u = 2 * uP + C_tot
        wr = int(np.count_nonzero((raw_u < -(1 << 19)) | (raw_u >= (1 << 19))))
        coll = len(uP) - len(np.unique(raw_u))
        print(f"\n[inc_p1_13={inc_113}] bias={mean_bias:+d} D_za=[{D_za.min()},{D_za.max()}] D_zb=[{D_zb.min()},{D_zb.max()}] | err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} | wr={wr} coll={coll}", flush=True)

        # Shift small constant between D_za and D_zb so D_zb >= 0 ALWAYS (e.g. min(D_zb) == 0)!
        if D_zb.min() < 0:
            sh = -int(D_zb.min())
            D_zb_s = D_zb + sh
            D_za_s = D_za - sh
        else:
            D_zb_s, D_za_s = D_zb, D_za
        # Wait: keep D_za_s >= 0 too! If D_zb < 0 happens, shift by +4 on D_za? Check min(D_zb) first!
        print(f"  Shifted: D_za_s=[{D_za_s.min()},{D_za_s.max()}], D_zb_s=[{D_zb_s.min()},{D_zb_s.max()}]", flush=True)

        # Check EXACT bit-7 carry recovery (c_7) AND bit-12 carry recovery (c_12) on ALL 447,323 uP!
        N0 = (2 * uP) & ((1 << 20) - 1)
        lo7 = N0 & 127
        mid5 = (N0 >> 7) & 31
        H8 = (N0 >> 12) & 255

        # Step 1: lo7 + D_za -> lo7_mid, c_7 -> mid5_mid = (mid5 + c_7) & 31, c_12a = (mid5 + c_7) >> 5
        s7 = lo7 + D_za
        lo7_m = s7 & 127
        c7 = s7 >> 7
        sm5 = mid5 + c7
        mid5_m = sm5 & 31
        c12a = sm5 >> 5
        P_mid_m = ((H8 << 11) | (mid5_m << 6) | (lo7_m >> 1))
        P_mid_m = np.where(P_mid_m >= (1 << 18), P_mid_m - (1 << 19), P_mid_m)
        D_za_post, _, _ = eval_ho_v3_bit8(P_mid_m, include_p1_13=inc_113, off=0)
        c7_pred = (lo7_m < D_za_post).astype(np.int64)
        c7_mis_raw = int(np.count_nonzero(c7_pred != c7))
        c7_pred_co = np.where(c12a == 1, 1, c7_pred)
        c7_mis_co = int(np.count_nonzero(c7_pred_co != c7))
        print(f"  Bit-7 c_7 recovery: P(c7=1)={np.mean(c7):.4f}, P(c12a=1)={np.mean(c12a):.5f} | raw mis={c7_mis_raw}, with co_0 mis={c7_mis_co} / {len(uP)}", flush=True)

        # Step 2: test exact c_12 separability from (H8', N'[0..11])!
        L12_full = (N0 & 4095) + D_za + D_zb
        N_out = (N0 + D_za + D_zb) & ((1 << 20) - 1)
        H8_out = (N_out >> 12) & 255
        L12_out = N_out & 4095
        c12_tot = L12_full >> 12  # check values!
        print(f"  c12_tot values: {np.unique(c12_tot, return_counts=True)}", flush=True)
        ovlp = 0
        for h in range(256):
            m = (H8_out == h)
            m1 = m & (c12_tot == 1)
            m0 = m & (c12_tot == 0)
            if np.any(m1) and np.any(m0):
                if int(L12_out[m1].max()) >= int(L12_out[m0].min()):
                    ovlp += 1
        print(f"  c12 threshold overlap across 256 H8' bins: {ovlp} / 256!!", flush=True)

    # Run full 3.13M LP test on inc_113=True (coll=0, wr=0, ZERO N[0..6] reads!)
    print("\n=== Full 3,133,452-input 32r LP test for V3 Bit-7 Split (inc_p1_13=True, off=0,-1) ===", flush=True)
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, D_div2, z2; gc.collect()

    D_za_u, D_zb_u, C_id_u = eval_ho_v3_bit8(uP, include_p1_13=True, off=0)
    mb = int(round(float(np.mean(C_id_u - (D_za_u + D_zb_u)))))
    for off in (0, -1):
        D_za, D_zb, _ = eval_ho_v3_bit8(P19, include_p1_13=True, off=off)
        raw_N = 2 * P19 + D_za + D_zb + mb
        wr = int(np.count_nonzero((raw_N < -(1 << 19)) | (raw_N >= (1 << 19))))
        N20 = imodel._wrap(raw_N ^ f9, 20)
        y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
        W = imodel.end_word(k, y_m, digits=26, junk=True)
        del D_za, D_zb, raw_N, N20, y_m; gc.collect()
        sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
        sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
        del W; gc.collect()
        print(f"  V3 Bit-7 (inc_113=True, off={off:+d}, wr={wr}): 32r margin={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r margin={sl33:11.0f} (C~{cr33:.1f})", flush=True)


if __name__ == "__main__":
    main()
