#!/usr/bin/env python3
"""
Head-to-head comparison over ALL 3,133,452 inputs for m=6 (Q=35 and Q=34):
  Arch A: Plain delta/d DIV1 + DIV2 + H1(nb=12, k_cub=6/7, add_const=-1)
  Arch B: Self-Consistent SC-DIV1 (D = d*theta + alpha*theta^2) + DIV2 + tiny 6-bit H1_cub!
  Also checks exact Toffoli cost of SC-DIV1 corrections!
"""
import math
import os
import time

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, solve_lp_w26, tail_dt, MAX_X
from explore_m6_legal import h1_folded_hw


def corr_spec_sc(m, F1, a, fe, j, grid):
    """Self-consistent DIV1 per-row correction bits (exact for any m!)."""
    S = 9 - m
    al = 0.75 / ((1 << F1) * (4 ** S))
    bits = []
    dm = 0.0
    for i in range(j + 1, a + 1):
        w = al * (2.0 ** (i + j + 2))
        e = math.floor(math.log2(w))
        rem = w
        while rem > 0 and e > -60:
            if rem >= 2.0 ** e:
                rem -= 2.0 ** e
                if e >= grid:
                    bits.append((e, i))
                else:
                    dm += 0.5 * (2.0 ** e)
            e -= 1
    Kt = al * (2.0 ** (j + a + 2) - 3.0 * (4.0 ** j))
    if j == 0:
        Kt -= 0.5 if fe > 0 else -0.5
    Kq = int(round((Kt - dm) / (2.0 ** grid)))
    return bits, Kq


def ref_sc_div1(delta, d, m, F1, a, sched1, fe=2, tk=3):
    """Exact integer simulation of SC-DIV1 for any m."""
    FS = 20
    R = (delta.astype(np.int64) << F1) << FS
    sig = {}
    total_corr_bits = 0
    corr_layers = 0
    for t in range(a, -1, -1):
        neg = R < 0
        s = np.where(neg, -1, 1)
        R = R - s * (d << (t + FS))
        sig[t] = neg.astype(np.int64)
        bits, Kq = corr_spec_sc(m, F1, a, fe, t, -fe)
        total_corr_bits += len(bits)
        # Count greedy add layers for cost estimate
        pos_cnt = {}
        for e, i in bits:
            pos_cnt[e] = pos_cnt.get(e, 0) + 1
        if pos_cnt:
            corr_layers += max(pos_cnt.values())
        for e, i in bits:
            R = R + ((sig[i] ^ sig[t]) << (FS + e))
        R = R - (Kq << (FS - fe))
    R = (R >> FS) << FS
    for k, kk in enumerate(sched1, start=1):
        neg = R < 0
        s = np.where(neg, -1, 1)
        R = R - s * (tail_dt(d, kk) << (FS - k))
        sig[-k] = neg.astype(np.int64)
        if k <= tk:
            bits, Kq = corr_spec_sc(m, F1, a, fe, -k, 0)
            for e, i in bits:
                R = R + ((sig[i] ^ sig[-k]) << (FS + e))
            R = R - (Kq << FS)
    sig["fin"] = (R < 0).astype(np.int64)
    order = list(range(a, -1, -1)) + [-k for k in range(1, len(sched1) + 1)] + ["fin"]
    n = len(order)
    val = np.ones_like(delta, dtype=np.int64)
    for pos in range(1, n):
        val += (1 - sig[order[n - pos]]) << pos
    val -= sig[order[0]] << n
    return sig, val, total_corr_bits, corr_layers


def h1_sc_cubic_table(U, m, k_cub=6, add_const=-1):
    """Tiny cubic+quartic table ONLY for SC-DIV1 residual:
       true = (1+eps)^(-1/2) - 1; sc = -0.5 * (sqrt(1 + 3*eps) - 1) / 1.5
       Given U ~= sc * 2^26, invert sc to get eps, compute exact (true - sc) * 2^26!
       Read ONLY top k_cub magnitude bits + sign s (2^(k_cub+1) entries, 6..7 output bits!).
    """
    W = 26 - m  # 20 for m=6
    t_bits = W - 1  # 19
    sh_c = t_bits - k_cub
    s = (U < 0).astype(np.int64)
    T = np.where(U < 0, ~U, U)
    Tc = T >> sh_c
    # Build exact 2^(k_cub+1) lookup table!
    Tc_mid = (Tc.astype(np.float64) + 0.5) * (1 << sh_c)
    u_mid = np.where(s == 0, Tc_mid - 0.5, -(Tc_mid + 0.5))
    # sc = -0.5 * (sqrt(1 + 3*eps) - 1) / 1.5 => sqrt(1 + 3*eps) = 1 - 3*sc => 1 + 3*eps = (1 - 3*sc)^2
    # => eps = ((1 - 3*sc)^2 - 1) / 3 = -2*sc + 3*sc^2!
    sc = u_mid / (2.0 ** 26)
    eps = -2.0 * sc + 3.0 * sc * sc
    true_u = ((1.0 / np.sqrt(1.0 + eps)) - 1.0) * (2.0 ** 26)
    res_u = np.rint(true_u - u_mid).astype(np.int64) + add_const
    return res_u


def main():
    target, tol = get_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    n, k = ref_norm(x)
    m = 6
    Q, _ = ref_root(n, m)
    d = 2 * Q + 1
    delta = n - 64 * d * d

    print("=== ARCH A: Plain delta/d DIV1 + DIV2 + H1(nb=12, add_const=-1) ===", flush=True)
    # Test legal x2=0 and x2=1 schedules with nb=12, k_cub=6/7, bt=4/5!
    archA_cfgs = [
        ("A_F6_L6[001234]_L6[001234]_bt4_nb12c6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     4, 12, 6, 0, False),
        ("A_F6_L6[001234]_L6[001234]_bt5_nb12c6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],     5, 12, 6, 0, False),
        ("A_F6_L5[00123]_L7[0012345]_bt4_nb12c6",  6, 13, [0,0,1,2,3],     12, [0,0,1,2,3,4,5],   4, 12, 6, 0, False),
        ("A_F6_L5[00123]_L7x1[0001234]_bt4_nb12",  6, 13, [0,0,1,2,3],     12, [0,0,0,1,2,3,4],   4, 12, 6, 0, False),
        ("A_F7_L5[00123]_L6[001234]_bt4_nb12c6",   7, 14, [0,0,1,2,3],     13, [0,0,1,2,3,4],     4, 12, 6, 0, False),
        ("A_F7_L5[00123]_L6[001234]_bt5_nb12c6",   7, 14, [0,0,1,2,3],     13, [0,0,1,2,3,4],     5, 12, 6, 0, False),
        ("A_F6_L6x0_L6x1_bt4_nb12c6",              6, 13, [0,0,1,2,3,4],   13, [0,0,0,1,2,3],     4, 12, 6, 0, False),
        ("A_F6_L6x0_L6x1_bt5_nb12c6",              6, 13, [0,0,1,2,3,4],   13, [0,0,0,1,2,3],     5, 12, 6, 0, False),
        ("A_F6_L6x0_L6x1_bt4_nb12c6_S3PARK",       6, 13, [0,0,1,2,3,4],   13, [0,0,0,1,2,3],     4, 12, 6, 0, True),
    ]
    for name, F1, a1, s1, a2, s2, bt, nb, kc, dp, s3 in archA_cfgs:
        t0 = time.time()
        _, v1 = nr_div_line(delta, d, a1, s1, F_shift=F1)
        v1_in = v1 ^ (k >= 8).astype(np.int64) if s3 else v1
        _, v2 = nr_div_line(v1_in, d, a2, s2, F_shift=0)
        U = -(v2 + 1) >> 1
        h = h1_folded_hw(U, m, nb, k_cub=kc, drop_low_pairs=dp, add_const=-1)
        U_tot = U + h
        if s3:
            U_tot = U_tot ^ (k == 9).astype(np.int64)
        n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
        dt = time.time() - t0
        print(f"  [{name:39s}] wrap={n_wrap} raw={lp['raw_worst_ratio']:.3f}x "
              f"LP_m={lp['final_margin']:+.3e} ({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}) "
              f"C_rot={lp['c_rot']:.2f} ({dt:.1f}s)", flush=True)

    print("\n=== ARCH B: Self-Consistent SC-DIV1 + DIV2 + Tiny 6-bit Cubic Table ===", flush=True)
    archB_cfgs = [
        ("B_SC_F6_L6_L6_fe1_tk2_bt4_kc6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],   1, 2, 4, 6, False),
        ("B_SC_F6_L6_L6_fe0_tk2_bt4_kc6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],   0, 2, 4, 6, False),
        ("B_SC_F6_L6_L6_fe0_tk1_bt5_kc6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],   0, 1, 5, 6, False),
        ("B_SC_F6_L6_L6_fe0_tk0_bt4_kc6",  6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],   0, 0, 4, 6, False),
        ("B_SC_F6_L5_L7x1_fe0_tk1_bt4_kc6",6, 13, [0,0,1,2,3],     12, [0,0,0,1,2,3,4], 0, 1, 4, 6, False),
        ("B_SC_F6_L6_L6x1_fe0_tk1_bt4_kc5",6, 13, [0,0,1,2,3,4],   13, [0,0,0,1,2,3],   0, 1, 4, 5, False),
        ("B_SC_F6_L6_L6x1_fe0_tk1_bt4_kc6",6, 13, [0,0,1,2,3,4],   13, [0,0,0,1,2,3],   0, 1, 4, 6, False),
        ("B_SC_F6_L6_L6x1_fe0_tk1_bt5_kc6",6, 13, [0,0,1,2,3,4],   13, [0,0,0,1,2,3],   0, 1, 5, 6, False),
        ("B_SC_F6_L6_L6x1_fe0_tk1_bt4_S3", 6, 13, [0,0,1,2,3,4],   13, [0,0,0,1,2,3],   0, 1, 4, 6, True),
    ]
    for name, F1, a1, s1, a2, s2, fe, tk, bt, kc, s3 in archB_cfgs:
        t0 = time.time()
        _, v1, ncb, ncl = ref_sc_div1(delta, d, m, F1, a1, s1, fe=fe, tk=tk)
        v1_in = v1 ^ (k >= 8).astype(np.int64) if s3 else v1
        _, v2 = nr_div_line(v1_in, d, a2, s2, F_shift=0)
        U = -(v2 + 1) >> 1
        h = h1_sc_cubic_table(U, m, k_cub=kc, add_const=-1)
        U_tot = U + h
        if s3:
            U_tot = U_tot ^ (k == 9).astype(np.int64)
        n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
        dt = time.time() - t0
        print(f"  [{name:35s}] cb={ncb:2d} cl={ncl:2d} h:[{h.min():+d},{h.max():+d}] wrap={n_wrap} "
              f"raw={lp['raw_worst_ratio']:.3f}x LP_m={lp['final_margin']:+.3e} "
              f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}) C_rot={lp['c_rot']:.2f} ({dt:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
