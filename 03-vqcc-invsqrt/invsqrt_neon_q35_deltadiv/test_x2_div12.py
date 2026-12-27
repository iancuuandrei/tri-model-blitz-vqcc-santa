#!/usr/bin/env python3
"""
10-second test: x2=1 + lvl1 on DIV1 (and DIV2) -> cuts max |U - u_lin| from 2.33 -> ~1.15 LSBs!
Check what it unlocks:
  1. Ultra-cheap H1 (k_lo=6 8-piece PWL, 16-piece PWL, AND k_lo=7 hardware 3*S11+2*S10+1*S9!)
  2. MAIN bt = 4 AND bt = 5 (lvl=0 tail, -60 Tof in MAIN!)!
  3. Free-offset LP margin & C_rot!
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

# Compare DIV1/DIV2 schedules (all keep EXACT 20-bit U, held1=0, held2=0!):
#   A: s1=[0,0,0,1,2,3,4],   s2=[0,0,0,1,2,3,4]   (current lvl1)
#   B: s1=[0,0,0,0,1,2,3],   s2=[0,0,0,1,2,3,4]   (DIV1 x2=1 + lvl1, DIV2 lvl1)
#   C: s1=[0,0,0,0,1,2,3],   s2=[0,0,0,0,1,2,3]   (BOTH x2=1 + lvl1)
T = np.arange(1 << 13, dtype=np.int64)
t_mid = (T.astype(np.float64) + 0.5) * 64.0
cub_ex = 2.5 * t_mid**3 / 2**52

# Build ultra-cheap k_lo=6 H1: hq (3*S13 + 2*S12 + 1*S11 + t6) + 8-piece PWL + q_bit!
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

# 8-piece PWL (ONLY 3 bits kk=T[10..12] -> 4 tiny slope bits s4..s1 on T[6..9] + T[5]!):
kk = (T >> 10) & 7
r4 = (T >> 6) & 15
t5 = (T >> 5) & 1
B8 = [0, 0, 1, 5, 10, 19, 34, 53]
M8 = [0, 1, 2, 3, 5, 8, 10, 14]
U5 = [0, 0, 0, 0, 1, 0, 1, 1]
cub8 = np.zeros(1 << 13, dtype=np.int64)
for k_i in range(8):
    msk = (kk == k_i)
    mk, u5 = M8[k_i], U5[k_i]
    s4, s3, s2, s1_ = (mk >> 3) & 1, (mk >> 2) & 1, (mk >> 1) & 1, mk & 1
    cub8[msk] = B8[k_i] + s4 * r4[msk] + s3 * (r4[msk] >> 1) + s2 * (r4[msk] >> 2) + s1_ * (r4[msk] >> 3) + u5 * t5[msk]
q_bit = ((T >> 12) & 1) & ((T >> 11) & 1) & (((T >> 10) & 1) | ((T >> 9) & 1))
h_pwl8 = np.stack([hq + q_bit + cub8, hq + q_bit - cub8], axis=0)

# Also build exact nc=7 odd+even (for comparison)
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_nc7 = np.zeros((2, 1 << 13), dtype=np.int64)
for sv, hid in ((0, h_id_0), (1, h_id_1)):
    res = hid - hq.astype(np.float64)
    for idx in range(128):
        lo, hi = idx << 6, (idx + 1) << 6
        h_nc7[sv, lo:hi] = hq[lo:hi] + int(np.rint(0.5 * (res[lo:hi].min() + res[lo:hi].max())))

# Also build k_lo = 7 HARDWARE (12-bit T12: 3*S11 + 2*S10 + 1*S9 + t5 + 8-piece PWL!)
T12 = np.arange(1 << 12, dtype=np.int64)
S11_12 = np.zeros(1 << 12, dtype=np.int64)
for i in range(6, 12): S11_12 += ((T12 >> i) & 1) << (2 * i - 12)
S10_12 = np.zeros(1 << 12, dtype=np.int64)
S9_12 = np.zeros(1 << 12, dtype=np.int64)
for j in range(12):
    tj = (T12 >> j) & 1
    for i in range(j):
        ti = (T12 >> i) & 1
        if i + j >= 11: S11_12 += (ti & tj) << (i + j - 11)
        elif i + j == 10: S10_12 += (ti & tj)
        elif i + j == 9: S9_12 += (ti & tj)
hq12 = (3 * S11_12 + 2 * S10_12 + 1 * S9_12 + ((T12 >> 5) & 1) + 1) >> 1
t12_mid = (T12.astype(np.float64) + 0.5) * 128.0
h12_0 = 1.5 * t12_mid**2 / 2**26 + 2.5 * t12_mid**3 / 2**52 + 4.375 * t12_mid**4 / 2**78
h12_1 = 1.5 * t12_mid**2 / 2**26 - 2.5 * t12_mid**3 / 2**52 + 4.375 * t12_mid**4 / 2**78
# 8-piece PWL on T12: kk = T12[9..11], r4 = T12[5..8], t4 = T12[4]
kk12 = (T12 >> 9) & 7
r4_12 = (T12 >> 5) & 15
t4_12 = (T12 >> 4) & 1
cub8_12 = np.zeros(1 << 12, dtype=np.int64)
for k_i in range(8):
    msk = (kk12 == k_i)
    mk, u5 = M8[k_i], U5[k_i]
    s4, s3, s2, s1_ = (mk >> 3) & 1, (mk >> 2) & 1, (mk >> 1) & 1, mk & 1
    cub8_12[msk] = B8[k_i] + s4 * r4_12[msk] + s3 * (r4_12[msk] >> 1) + s2 * (r4_12[msk] >> 2) + s1_ * (r4_12[msk] >> 3) + u5 * t4_12[msk]
q12 = ((T12 >> 11) & 1) & ((T12 >> 10) & 1) & (((T12 >> 9) & 1) | ((T12 >> 8) & 1))
h12_pwl8 = np.stack([hq12 + q12 + cub8_12, hq12 + q12 - cub8_12], axis=0)

for cname, sc1, sc2 in (
    ("B: DIV1(x2+lvl1), DIV2(lvl1)", [0,0,0,0,1,2,3], [0,0,0,1,2,3,4]),
    ("C: BOTH(x2+lvl1)",             [0,0,0,0,1,2,3], [0,0,0,0,1,2,3]),
):
    _, v1 = nr_div_line(delta, d, 11, sc1, F_shift=4)
    _, v2 = nr_div_line(v1, d, 12, sc2, F_shift=0)
    U = -(v2 + 1) >> 1
    eU = np.abs(U.astype(np.float64) - u_lin_ex)
    s_u = (U < 0).astype(np.int64)
    T_u = np.where(U < 0, ~U, U)
    print(f"\n================ {cname}: max |U - u_lin| = {eU.max():.3f} LSBs ({eU.max()/4:.3f}x tol) ================", flush=True)
    for hname, htbl, sh in (("k6_pwl8", h_pwl8, 6), ("k6_nc7 ", h_nc7, 6), ("k7_pwl8", h12_pwl8, 7)):
        mx = int((U + htbl[s_u, T_u >> sh]).max())
        sh_c = min(0, 524287 - mx)
        ht = np.maximum(htbl + sh_c, 0)
        U_tot = U + ht[s_u, T_u >> sh]
        for bt in (4, 5):
            Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
            lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
            print(f"  {hname} bt={bt}: raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
                  f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)
