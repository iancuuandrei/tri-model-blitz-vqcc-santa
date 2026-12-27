#!/usr/bin/env python3
"""
5-second test of F1=5 (21 digits of DIV1 fed DIRECTLY into 21-wire R2 with NO extra odd-center wire!)
-> DIV2 (a2=12, L2=7, lvl1) -> EXACT 20-bit U (held1=0, held2=0, live_at_U=30, peak=35q)!
Checks:
  1. max |U - u_lin| (should drop from 2.33 -> ~1.3 LSBs!)
  2. ZERO-7b-LUT 16-piece PWL H1 LP margin (33r AND 32r! bt=3, 4, 5!)
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from lp_solver import solve_lp_w26

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 64 * d * d
eps = delta.astype(np.float64) / (64.0 * d.astype(np.float64) ** 2)
u_lin_ex = -0.5 * eps * (2.0 ** 26)

# F1=5, a1=12, s1=[0,0,0,1,2,3,4] -> 21 digits!
# Value of 21-bit signed two's complement register R2_direct = [~dig1[20], ..., ~dig1[1], dig1[0]]
# Notice div2_input_odd had val1 = 1 + 2 * B (22 bits); dropping bit 0 (`1`) gives R2_direct = (val1 - 1) >> 1 (21 bits!!)!
s1 = [0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4]
sigs1, val1 = nr_div_line(delta, d, 12, s1, F_shift=5)
R2_direct = (val1 - 1) >> 1   # EXACT 21-bit signed two's complement of the 21 digits of DIV1!
print(f"F1=5 DIV1: n_digits={len(sigs1)}, R2_direct range=[{R2_direct.min()}, {R2_direct.max()}] (21b signed: [{-(1<<20)}, {(1<<20)-1}])", flush=True)

# DIV2 on R2_direct (21 wires! a2 = 12, s2 = [0,0,0,1,2,3,4] -> 21 digits -> 20-bit U!)
sigs2, val2 = nr_div_line(R2_direct, d, 12, s2, F_shift=0)
U = -(val2 + 1) >> 1
eU = np.abs(U.astype(np.float64) - u_lin_ex)
print(f"F5_DIRECT_R2 (lvl1): U range=[{U.min()}, {U.max()}], max |U - u_lin| = {eU.max():.3f} LSBs ({eU.max()/4:.3f}x tol)!!", flush=True)

# Also check DIV2 with F2=0 vs F2=1 (wait: R2_direct is 21 bits in [-2^20, 2^20), val1 = 2^13 * delta/d,
# so R2_direct = 2^12 * delta/d (EXACT SAME SCALE as F1=4's odd-centered val1 = 2^12 * delta/d, EXCEPT 2x finer LSB!!))!
# Check the ZERO-7b-LUT 16-piece Joint PWL+T5 H1 from synth_all_progs_m6.py!
T = np.arange(1 << 13, dtype=np.int64)
t_mid = (T.astype(np.float64) + 0.5) * 64.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78

S13 = np.zeros(1 << 13, dtype=np.int64)
for i in range(7, 13): S13 += ((T >> i) & 1) << (2 * i - 14)
S12 = np.zeros(1 << 13, dtype=np.int64)
S11 = np.zeros(1 << 13, dtype=np.int64)
for j in range(13):
    tj = (T >> j) & 1
    for i in range(j):
        ti = (T >> i) & 1
        if i + j >= 13: S13 += (ti & tj) << (i + j - 13)
        elif i + j == 12: S12 += (ti & tj)
        elif i + j == 11: S11 += (ti & tj)
hq = (3 * S13 + 2 * S12 + 1 * S11 + ((T >> 6) & 1) + 1) >> 1

# Exact parameters from task-618 (ZERO 7-bit LUT — ONLY 4-bit T[9..12] functions!)
EV16 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1]
B16  = [0, 0, 0, 1, 2, 2, 4, 7, 10, 14, 19, 26, 34, 43, 54, 66]
A16  = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 2]
b16  = [0, 0, 0, 0, 0, 1, 1, 1, -1, -1, 0, 0, 0, 1, 1, 0]
c16  = [0, 0, 0, 0, 0, -1, -1, 0, 0, 1, -1, 0, 1, -1, 0, -1]
u5_16 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1]

kk4 = (T >> 9) & 15
r3 = (T >> 6) & 7
t5 = (T >> 5) & 1
h_pwl = np.zeros((2, 1 << 13), dtype=np.int64)
for k_i in range(16):
    msk = (kk4 == k_i)
    sl = A16[k_i] * r3[msk] + b16[k_i] * (r3[msk] >> 1) + c16[k_i] * (r3[msk] >> 2) + u5_16[k_i] * t5[msk]
    h_pwl[0, msk] = hq[msk] + EV16[k_i] + B16[k_i] + sl
    h_pwl[1, msk] = hq[msk] + EV16[k_i] - B16[k_i] - sl

s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)
U_tot = U + h_pwl[s_u, T_u >> 6]
print(f"U_tot range=[{U_tot.min()}, {U_tot.max()}], wrap={int(np.sum((U_tot<-(1<<19))|(U_tot>=(1<<19))))}", flush=True)

for bt in (3, 4, 5):
    Y_bt, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26(Y_bt, k, target, tol, n_tun_wraps=7, free_offset=True)
    print(f"  ZERO-7b-LUT PWL LP (bt={bt}, 33r): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
          f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)
