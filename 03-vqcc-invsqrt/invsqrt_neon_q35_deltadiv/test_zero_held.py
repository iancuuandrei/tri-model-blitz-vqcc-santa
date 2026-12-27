#!/usr/bin/env python3
"""
Test ZERO-HELD-WIRE m=6 configs (F4_L7_L7 -> R1=21w, R2=22w, held1=0, held2=0, fits Q=34 & Q=35!)
AND compare with 1-held-wire (F5_L7_L6) and exact H1 (nb=12/13, rounding -0.5 vs -1) + 1-AND tail carry!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, solve_lp_w26, tail_dt, MAX_X
from explore_m6_legal import h1_folded_hw

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 64 * d * d
eps = delta.astype(np.float64) / (64.0 * d.astype(np.float64) ** 2)
u_lin_ex = -0.5 * eps * (2.0 ** 26)


def nr_div_with_carry_rule(R_init, d, a, sched, F_shift=0, exact_last=0):
    """Test how much precision we gain if the last `exact_last` rotation rows use exact d (level-1 or 1-AND rule)."""
    FS = len(sched) + 2
    R = (R_init.astype(np.int64) << F_shift) << FS
    sigs = []
    for t in range(a, -1, -1):
        neg = R < 0
        s = np.where(neg, -1, 1)
        R = R - s * (d << (t + FS))
        sigs.append(neg.astype(np.int64))
    L = len(sched)
    for idx, kk in enumerate(sched):
        k_row = idx + 1
        neg = R < 0
        s = np.where(neg, -1, 1)
        # If exact_last > 0, reduce kk by 1 on rows with kk >= 3 (simulates 1-bit finer carry-in / level-1!)
        kk_eff = max(0, kk - exact_last) if kk >= 2 else kk
        R = R - s * (tail_dt(d, kk_eff) << (FS - k_row))
        sigs.append(neg.astype(np.int64))
    sigs.append((R < 0).astype(np.int64))
    n_d = len(sigs)
    val = np.ones_like(R_init, dtype=np.int64)
    for pos in range(1, n_d):
        val += (1 - sigs[n_d - pos]) << pos
    val -= sigs[0] << n_d
    return sigs, val


def h1_centered(U, m, nb, k_cub=7, round_bias=0.5):
    """Same as h1_folded_hw but with tunable rounding offset `round_bias` in half-units (0.0 -> floor, 0.5 -> -0.25, 1.0 -> round)."""
    W = 26 - m
    t_bits = W - 1
    sh = t_bits - nb
    s = (U < 0).astype(np.int64)
    T = np.where(U < 0, ~U, U)
    Tf = T >> sh
    rsh = 26 - 2 * sh
    quad_half = (3.0 * ((Tf.astype(np.float64) + 0.5) ** 2)) / (2.0 ** rsh)
    sh_c = t_bits - k_cub
    Tc = T >> sh_c
    Tc_mid = (Tc.astype(np.float64) + 0.5) * (1 << sh_c)
    uc = np.where(s == 0, Tc_mid - 0.5, -(Tc_mid + 0.5))
    cub_half = 2.0 * (2.5 * (uc ** 3) / (2.0 ** 52) + 4.375 * (uc ** 4) / (2.0 ** 78) + 7.875 * (uc ** 5) / (2.0 ** 104))
    h_int = np.floor((quad_half + cub_half + round_bias) / 2.0).astype(np.int64)
    return h_int


# First check DIV1 + DIV2 error for zero-held F4_L7_L7 and 1-held F5_L7_L6!
print("=== DIV1 + DIV2 error (LSBs of U; 1 tol = 4.0 LSBs) ===", flush=True)
for name, F1, a1, s1, a2, s2, ex1, ex2 in [
    ("F4_L7_L7_zeroheld",         4, 11, [0,0,1,2,3,4,5], 12, [0,0,1,2,3,4,5], 0, 0),
    ("F4_L7_L7_ex1_1",            4, 11, [0,0,1,2,3,4,5], 12, [0,0,1,2,3,4,5], 1, 1),
    ("F5_L7_L6_1held2",           5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4],   0, 0),
    ("F5_L7_L6_ex1_0",            5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4],   1, 0),
    ("F5_L7_L6_ex1_1",            5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4],   1, 1),
    ("F6_L6_L6_1held1_1held2",    6, 13, [0,0,1,2,3,4],   13, [0,0,1,2,3,4],   0, 0),
    ("F5_L7_L7_dropU0_zeroheld",  5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4,5], 0, 0),
]:
    _, v1 = nr_div_with_carry_rule(delta, d, a1, s1, F_shift=F1, exact_last=ex1)
    _, v2 = nr_div_with_carry_rule(v1, d, a2, s2, F_shift=0, exact_last=ex2)
    U = -(v2 + 1) >> (2 if "dropU0" in name else 1)
    eU = np.abs(U.astype(np.float64) - u_lin_ex)
    print(f"  {name:28s}: max |U-u_lin| = {eU.max():.3f} ({eU.max()/4.0:.3f}x tol), U:[{U.min()},{U.max()}]", flush=True)

print("\n=== Full 3.13M LP tests ===", flush=True)
tests = [
    ("F4_L7_L7_bt3_nb12c7_rb0.5",   4, 11, [0,0,1,2,3,4,5], 12, [0,0,1,2,3,4,5], 0, 0, 3, 12, 7, 0.5, False),
    ("F4_L7_L7_bt3_nb13c7_rb0.5",   4, 11, [0,0,1,2,3,4,5], 12, [0,0,1,2,3,4,5], 0, 0, 3, 13, 7, 0.5, False),
    ("F4_L7_L7_ex1_bt4_nb12c7",     4, 11, [0,0,1,2,3,4,5], 12, [0,0,1,2,3,4,5], 1, 1, 4, 12, 7, 0.5, False),
    ("F5_L7_L6_bt3_nb12c7_rb0.5",   5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4],   0, 0, 3, 12, 7, 0.5, False),
    ("F5_L7_L6_bt4_nb12c7_rb0.5",   5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4],   0, 0, 4, 12, 7, 0.5, False),
    ("F5_L7_L6_bt3_nb13c7_rb0.5",   5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4],   0, 0, 3, 13, 7, 0.5, False),
    ("F5_L7_L6_bt4_nb13c7_rb0.5",   5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4],   0, 0, 4, 13, 7, 0.5, False),
    ("F5_L7_L6_bt3_nb12c7_S3PARK",  5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4],   0, 0, 3, 12, 7, 0.5, True),
    ("F5_L7_L7_drop_bt4_nb12c7",    5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4,5], 0, 0, 4, 12, 7, 0.5, False),
    ("F5_L7_L7_drop_bt4_nb13c7",    5, 12, [0,0,1,2,3,4,5], 13, [0,0,1,2,3,4,5], 0, 0, 4, 13, 7, 0.5, False),
]

for name, F1, a1, s1, a2, s2, ex1, ex2, bt, nb, kc, rb, s3 in tests:
    t0 = time.time()
    _, v1 = nr_div_with_carry_rule(delta, d, a1, s1, F_shift=F1, exact_last=ex1)
    v1_in = v1 ^ (k >= 8).astype(np.int64) if s3 else v1
    _, v2 = nr_div_with_carry_rule(v1_in, d, a2, s2, F_shift=0, exact_last=ex2)
    U = -(v2 + 1) >> (2 if "drop" in name else 1)
    h = h1_centered(U, m, nb, k_cub=kc, round_bias=rb)
    U_tot = U + h
    if s3:
        U_tot = U_tot ^ (k == 9).astype(np.int64)
    n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
    dt = time.time() - t0
    print(f"  [{name:28s}] wrap={n_wrap:2d} raw={lp['raw_worst_ratio']:.3f}x "
          f"LP_m={lp['final_margin']:+.3e} ({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}) "
          f"C_rot={lp['c_rot']:.2f} ({dt:.1f}s)", flush=True)
