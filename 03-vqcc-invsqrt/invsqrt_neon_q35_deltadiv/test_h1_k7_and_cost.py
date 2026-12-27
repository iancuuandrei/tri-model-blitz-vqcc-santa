#!/usr/bin/env python3
"""
15-second decisive comparison:
1. Test k_lo = 7 (nb = 12, T = U[7..18]) with F4_L7_L7 (lvl1) in FULL 3.13M LP (bt=3 & bt=4)!
   Check Step 2 q_pre/q_post error at k_lo = 7 (margin +-64 LSBs!!)!
2. Test k_lo = 6 (nb = 13) with ultra-clean H1 Step 1 (max |h-h_id| < 1.3 LSBs -> LP_m ~ +1e8, C_rot ~ 230!)
   AND exact 0-error Step 2 H_3 (units of 8 LSBs) / H_2 (units of 4 LSBs) on ALL 1,040,468 U!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, solve_lp_w26, MAX_X

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 64 * d * d

s1 = [0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4]
_, v1 = nr_div_line(delta, d, 11, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 12, s2, F_shift=0)
U = -(v2 + 1) >> 1
s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)

# ---------------------------------------------------------------------------
# TEST 1: k_lo = 7 (nb = 12, T12 = T >> 7, 128 LSBs per bucket!)
# ---------------------------------------------------------------------------
print("=== TEST 1: k_lo = 7 (nb = 12) ideal & hardware in FULL 3.13M LP ===", flush=True)
T12 = np.arange(1 << 12, dtype=np.int64)
t12_mid = (T12.astype(np.float64) + 0.5) * 128.0
h12_id0 = np.rint(1.5 * t12_mid**2 / 2**26 + 2.5 * t12_mid**3 / 2**52 + 4.375 * t12_mid**4 / 2**78).astype(np.int64)
h12_id1 = np.rint(1.5 * t12_mid**2 / 2**26 - 2.5 * t12_mid**3 / 2**52 + 4.375 * t12_mid**4 / 2**78).astype(np.int64)
h12_tbl = np.stack([h12_id0, h12_id1], axis=0)
# Prevent wrap
mx12 = int((U + h12_tbl[s_u, T_u >> 7]).max())
sh12 = min(0, 524287 - mx12)
h12_tbl = np.maximum(h12_tbl + sh12, 0)
U_tot12 = U + h12_tbl[s_u, T_u >> 7]
print(f"  k_lo=7 ideal: sh={sh12}, U_tot=[{U_tot12.min()},{U_tot12.max()}], wrap={int(np.sum((U_tot12<-(1<<19))|(U_tot12>=(1<<19))))}", flush=True)
for bt in (3, 4):
    Y, _, _ = ref_main_w26((1 << 26) + U_tot12, d, m, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
    print(f"  k_lo=7 IDEAL LP (bt={bt}): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
          f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# Also check k_lo = 7 HARDWARE (3*S11 + 2*S10 + 1*S9 on 12-bit T12!)
# Exact 2*h_quad = 3*(128*T12)^2 / 2^26 = 3 * T12^2 / 2^12!
# Diagonal: i >= 6 exact (2*i - 12); pairs: i+j >= 11 exact (i+j - 11)!
S11_12 = np.zeros(1 << 12, dtype=np.int64)
for i in range(6, 12):
    S11_12 += ((T12 >> i) & 1) << (2 * i - 12)
S10_12 = np.zeros(1 << 12, dtype=np.int64)
S9_12  = np.zeros(1 << 12, dtype=np.int64)
for j in range(12):
    tj = (T12 >> j) & 1
    for i in range(j):
        ti = (T12 >> i) & 1
        if i + j >= 11:
            S11_12 += (ti & tj) << (i + j - 11)
        elif i + j == 10:
            S10_12 += (ti & tj)
        elif i + j == 9:
            S9_12 += (ti & tj)
hq12 = (3 * S11_12 + 2 * S10_12 + 1 * S9_12 + ((T12 >> 5) & 1) + 1) >> 1
h12_q_ex = 1.5 * t12_mid**2 / 2**26
print(f"  k_lo=7 hw quad max err vs ideal bucket = {np.max(np.abs(hq12 - h12_q_ex)):.3f} LSBs", flush=True)

# Check k_lo = 7 Step 2 q_pre / q_post!
u_lo, u_hi = int(U.min()) - 50, int(U.max()) + 1
all_U = np.arange(u_lo, u_hi + 1, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all12 = h12_tbl[s_all, T_all >> 7]
U_new12 = all_U + h_all12
C12 = (U_new12 >> 7) - (all_U >> 7)
c0_12 = C12 & 1
q_12 = C12 >> 1
L_new12 = U_new12 & 127
T_new12 = np.where(s_all == 0, U_new12, ~U_new12)
print(f"  k_lo=7 Step 2: C=[{C12.min()},{C12.max()}], q=[{q_12.min()},{q_12.max()}] (ONLY 5 bits!)", flush=True)

# Test TINY b_top = 7 (T7 = T >> 12, ONLY 7 bits!! 128 buckets!) with H_5 (units of 32 LSBs!!) at k_lo = 7!
def hw_H4_T7(T7):
    # Exact 3 * (T7 + 0.5)^2 / 128 (units of 16 LSBs!! range 0..384):
    # Wait: t = 4096 * (T7 + 0.5), h/16 = 3/2 * 4096^2 * (T7+0.5)^2 / 2^30 = 3*(T7+0.5)^2 / 128!
    S6 = np.zeros_like(T7)
    for i in (4, 5, 6):
        S6 += ((T7 >> i) & 1) << (2 * i - 7)
    S5 = np.zeros_like(T7)
    S4 = np.zeros_like(T7)
    for j in range(7):
        tj = (T7 >> j) & 1
        for i in range(j):
            ti = (T7 >> i) & 1
            if i + j >= 6:
                S6 += (ti & tj) << (i + j - 6)
            elif i + j == 5:
                S5 += (ti & tj)
            elif i + j == 4:
                S4 += (ti & tj)
    lin = 1 * ((T7 >> 6) & 1) + 1 * ((T7 >> 3) & 1)
    return 3 * S6 + 2 * S5 + 1 * S4 + lin

def cub3_16_pre(T7):
    a, b, c_ = (T7 >> 6) & 1, (T7 >> 5) & 1, (T7 >> 4) & 1
    return a * (1 + 2 * b + c_)

def cub3_16_post(T7):
    a, b, c_ = (T7 >> 6) & 1, (T7 >> 5) & 1, (T7 >> 4) & 1
    return -(a * (1 + b + (b & c_)))

for tag, T7, cfn in (("PRE ", T_all >> 12, cub3_16_pre), ("POST", T_new12 >> 12, cub3_16_post)):
    H4 = hw_H4_T7(T7) + np.where(s_all == 0, cfn(T7), -cfn(T7))
    err_h = 16 * H4 - h_all12
    print(f"  k_lo=7 {tag} 16*H4(T7) - h: range=[{err_h.min():+d},{err_h.max():+d}] (half-span={(err_h.max()-err_h.min())/2:.1f} < 64?!)", flush=True)
    for lb in (1, 2, 3):
        sh_l = 7 - lb
        L_part = (L_new12 >> sh_l) << sh_l
        best_e, best_b = 999999999, None
        for b16 in range(-4, 16):
            q_rec = (16 * H4 + 16 * b16 - L_part - (c0_12 << 7)) >> 8
            e = int(np.sum(q_rec != q_12))
            if e < best_e:
                best_e, best_b = e, b16
        print(f"    L{lb}: bias_16={best_b:+d} -> q_err = {best_e} / {len(all_U)}", flush=True)

# ---------------------------------------------------------------------------
# TEST 2: k_lo = 6 Step 2 exact 0-error H_2 (units of 4 LSBs) & H_3_exact!
# ---------------------------------------------------------------------------
print("\n=== TEST 2: k_lo = 6 Step 2 exact 0-error check (H_2: units of 4 LSBs!) ===", flush=True)
T13 = np.arange(1 << 13, dtype=np.int64)
t13_mid = (T13.astype(np.float64) + 0.5) * 64.0
h13_0 = np.rint(1.5 * t13_mid**2 / 2**26 + 2.5 * t13_mid**3 / 2**52 + 4.375 * t13_mid**4 / 2**78).astype(np.int64)
h13_1 = np.rint(1.5 * t13_mid**2 / 2**26 - 2.5 * t13_mid**3 / 2**52 + 4.375 * t13_mid**4 / 2**78).astype(np.int64)
h13_tbl = np.stack([h13_0, h13_1], axis=0)
mx13 = int((U + h13_tbl[s_u, T_u >> 6]).max())
sh13 = min(0, 524287 - mx13)
h13_tbl = np.maximum(h13_tbl + sh13, 0)
h_all13 = h13_tbl[s_all, T_all >> 6]
U_new13 = all_U + h_all13
C13 = (U_new13 >> 6) - (all_U >> 6)
c0_13, q_13 = C13 & 1, C13 >> 1
L_new13 = U_new13 & 63
T_new13 = np.where(s_all == 0, U_new13, ~U_new13)

def hw_H2_T8(T8):
    # Exact 3 * (T8 + 0.5)^2 / 128 (units of 4 LSBs, range 0..1536):
    # Diagonal: i >= 4 exact 3 * 2^(2i-7); i=3 -> 1.5!
    # Pairs: i+j >= 6 exact 3 * 2^(i+j-6); i+j == 5 -> 1.5 (~2); i+j == 4 -> 0.75 (~1)!
    # Linear +3*T8/128: tau_7 -> 3, tau_6 -> 1.5 (~2), tau_5 -> 0.75 (~1)
    S6 = np.zeros_like(T8)
    for i in (4, 5, 6, 7):
        S6 += ((T8 >> i) & 1) << (2 * i - 7)
    S5 = np.zeros_like(T8)
    S4 = np.zeros_like(T8)
    for j in range(8):
        tj = (T8 >> j) & 1
        for i in range(j):
            ti = (T8 >> i) & 1
            if i + j >= 6:
                S6 += (ti & tj) << (i + j - 6)
            elif i + j == 5:
                S5 += (ti & tj)
            elif i + j == 4:
                S4 += (ti & tj)
    lin = 3 * ((T8 >> 7) & 1) + 2 * ((T8 >> 6) & 1) + 1 * ((T8 >> 5) & 1) + 2 * ((T8 >> 3) & 1)
    return 3 * S6 + 2 * S5 + 1 * S4 + lin

# Exact 4-bit cubic in units of 4 LSBs (T8[4..7], 0..20 for PRE, 0..-16 for POST)
for tag, T8, coeff in (("PRE ", T_all >> 11, +2.5), ("POST", T_new13 >> 11, -2.0)):
    # Exact cubic at T8[4..7]
    k4 = T8 >> 4
    c4_tbl = np.rint(coeff * (((k4 + 0.5) * 16.0 * 2048.0)**3 / 2**52) / 4.0).astype(np.int64)
    H2 = hw_H2_T8(T8) + np.where(s_all == 0, c4_tbl, -c4_tbl)
    err_h = 4 * H2 - h_all13
    print(f"  k_lo=6 {tag} 4*H2(T8) - h: range=[{err_h.min():+d},{err_h.max():+d}] (half-span={(err_h.max()-err_h.min())/2:.1f} < 32?!)", flush=True)
    for lb in (2, 3, 4, 6):
        sh_l = 6 - lb
        L_part = (L_new13 >> sh_l) << sh_l
        best_e, best_b = 999999999, None
        for b4 in range(10, 34):
            q_rec = (4 * H2 + 4 * b4 - L_part - (c0_13 << 6)) >> 7
            e = int(np.sum(q_rec != q_13))
            if e < best_e:
                best_e, best_b = e, b4
        print(f"    L{lb}: bias_4={best_b:+d} -> q_err = {best_e} / {len(all_U)}", flush=True)
