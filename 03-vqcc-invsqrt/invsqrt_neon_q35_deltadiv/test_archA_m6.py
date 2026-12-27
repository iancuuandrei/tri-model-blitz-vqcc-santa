#!/usr/bin/env python3
"""
Targeted Arch A (PLAIN delta/d DIV1 + DIV2 + folded H1 + MAIN) precision sweep for m=6 (Q=35 and Q=34)!
ZERO SC-DIV1 correction layers -> saves ~300 Toffolis over Arch B!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, solve_lp_w26, MAX_X
from explore_m6_legal import h1_folded_hw

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 64 * d * d

# Check F7_L5[0,0,1,2,3] + L6x1[0,0,0,1,2,3] (EXACT hardware legal: R1=23w, R2=22+1=23w -> <=33 live @Q35!)
# Also check F6_L5[0,0,1,2,3] + L7x2[0,0,0,0,1,2,3] (R1=22w, R2=21+2=23w -> <=33 live @Q35!)
# Also check F7_L5[0,0,1,2,3] + L6[0,0,1,2,3,4] with bt=3!
# Also check exact H1 error (nb=11, 12, 13; drop_low_pairs=0, 1, 2; add_const=0 vs -1 vs floor-rounding)!
cfgs = [
    # (name, F1, a1, s1, a2, s2, bt, nb, kc, dp, h_bias, s3)
    ("F7_L5_L6x1_bt4_nb12c6_b0",   7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   4, 12, 6, 0,  0, False),
    ("F7_L5_L6x1_bt4_nb12c6_bm1",  7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   4, 12, 6, 0, -1, False),
    ("F7_L5_L6x1_bt3_nb12c6_bm1",  7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   3, 12, 6, 0, -1, False),
    ("F7_L5_L6x1_bt4_nb12c7_bm1",  7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   4, 12, 7, 0, -1, False),
    ("F7_L5_L6x1_bt3_nb12c7_bm1",  7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   3, 12, 7, 0, -1, False),
    ("F7_L5_L6x1_bt4_nb11c6_bm1",  7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   4, 11, 6, 0, -1, False),
    ("F7_L5_L6x1_bt3_nb11c7_bm1",  7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   3, 11, 7, 0, -1, False),
    ("F7_L5_L6x1_bt3_nb12c6_dp1",  7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   3, 12, 6, 1, -1, False),
    ("F7_L5_L6x1_bt4_nb12c6_S3",   7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   4, 12, 6, 0, -1, True),
    ("F7_L5_L6x0_bt3_nb12c7_bm1",  7, 14, [0,0,1,2,3], 13, [0,0,1,2,3,4],   3, 12, 7, 0, -1, False),
    ("F6_L5_L7x2_bt4_nb12c6_bm1",  6, 13, [0,0,1,2,3], 12, [0,0,0,0,1,2,3], 4, 12, 6, 0, -1, False),
    ("F7_L5_L6x1_bt5_nb12c7_bm1",  7, 14, [0,0,1,2,3], 13, [0,0,0,1,2,3],   5, 12, 7, 0, -1, False),
]

for name, F1, a1, s1, a2, s2, bt, nb, kc, dp, h_bias, s3 in cfgs:
    t0 = time.time()
    _, v1 = nr_div_line(delta, d, a1, s1, F_shift=F1)
    v1_in = v1 ^ (k >= 8).astype(np.int64) if s3 else v1
    _, v2 = nr_div_line(v1_in, d, a2, s2, F_shift=0)
    U = -(v2 + 1) >> 1
    h = h1_folded_hw(U, m, nb, k_cub=kc, drop_low_pairs=dp, add_const=h_bias)
    U_tot = U + h
    if s3:
        U_tot = U_tot ^ (k == 9).astype(np.int64)
    n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
    dt = time.time() - t0
    print(f"[{name:28s}] wrap={n_wrap:2d} raw={lp['raw_worst_ratio']:.3f}x "
          f"LP_m={lp['final_margin']:+.3e} ({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}) "
          f"C_rot={lp['c_rot']:.2f} ({dt:.1f}s)", flush=True)
