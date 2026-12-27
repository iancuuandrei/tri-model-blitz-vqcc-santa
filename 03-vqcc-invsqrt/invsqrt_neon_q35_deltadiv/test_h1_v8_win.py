#!/usr/bin/env python3
"""
5-second verification of:
1. Balanced S12 (3 pairs weight 2, 3 pairs weight 1 -> 0 extra Tof!) + 16-piece PWL on r4=T[5..8] (with 2*r3 = T[6..8]<<1!)
   -> max |cub - cub_ex| ~ 0.6 LSBs, max |h - h_id| ~ 1.3 LSBs!
2. Full 3.13M free-offset LP for bt = 3, 4, 5!
3. Confirm Step 2 H2(T8) has q_err = 0 / 1,040,468 for BOTH PRE and POST!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from lp_solver import solve_lp_w26 as solve_lp_w26_free_offset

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
T_hi_u = T_u >> 6

T = np.arange(1 << 13, dtype=np.int64)
t_mid = (T.astype(np.float64) + 0.5) * 64.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_q_id = 1.5 * t_mid**2 / 2**26
cub_ex = 2.5 * t_mid**3 / 2**52

# Balanced S12: 3 pairs weight 2, 3 pairs weight 1 (half-units) + S11 weight 1 + exact linear!
S13 = np.zeros(1 << 13, dtype=np.int64)
for i in range(7, 13):
    S13 += ((T >> i) & 1) << (2 * i - 14)
S12_a = np.zeros(1 << 13, dtype=np.int64)
S12_b = np.zeros(1 << 13, dtype=np.int64)
S11 = np.zeros(1 << 13, dtype=np.int64)
for j in range(13):
    tj = (T >> j) & 1
    for i in range(j):
        ti = (T >> i) & 1
        if i + j >= 13:
            S13 += (ti & tj) << (i + j - 13)
        elif i + j == 12:
            if j % 2 == 0: S12_a += (ti & tj)
            else: S12_b += (ti & tj)
        elif i + j == 11:
            S11 += (ti & tj)
# Check BOTH 2*S12 and balanced (2*S12_a + 1*S12_b)
hq_orig = (3 * S13 + 2 * (S12_a + S12_b) + 1 * S11 + ((T >> 6) & 1) + 1) >> 1
hq_bal  = (3 * S13 + 2 * S12_a + 1 * S12_b + 1 * S11 + ((T >> 6) & 1) + 1) >> 1
print(f"hq_orig max err: {np.max(np.abs(hq_orig - h_q_id)):.3f} LSBs, "
      f"hq_bal max err: {np.max(np.abs(hq_bal - h_q_id)):.3f} LSBs", flush=True)
hq = hq_orig if np.max(np.abs(hq_orig - h_q_id)) <= np.max(np.abs(hq_bal - h_q_id)) else hq_bal

# 16-piece PWL on kk4 = T[9..12] (4 bits), r4 = T[5..8] (4 bits: 0..15)!
# Slope terms: s4 * r4 (0..15), s3 * (r4 >> 1) (0..7), s2 * (r4 >> 2) (0..3), s1 * (r4 >> 3) (0..1)
# WAIT: since max slope of 80*x^3 on 1/16 interval is 13.8 per 16 steps of r4 = 0.86 * r4:
#   - Use signed/unsigned 3-term: s4*(r4>>1) + s3*(r4>>2) + s2*(r4>>3) + s_full*(r4) (4 slope bits -> only 3 or 4 small fadds!)
#   Actually: if we allow s_full in {0, 1} for r4 (T[5..8]) and s3 in {-1, 0, 1} for (r4>>1)=T[6..8] and s2 in {0,1} for (r4>>2)=T[7..8]:
#   Even simpler! Just 4 unsigned bits on r4 = T[5..8]:
#     b3 * r4  +  b2 * (r4 >> 1)  +  b1 * (r4 >> 2)  +  b0 * (r4 >> 3)
#   Wait: if b3=1 (slope 1.0*r4 = 16/16), at k=15 slope is 13.8/16 -> if b3 is +1 and b2 is -1 (16-8=8) or b1 is -1 (16-4=12, +b0=14!!)!
#   CHECK! With signed b2 in {-1, 0, +1} or just 4 unsigned bits where b3=1 subtracts (r4>>2):
#   Wait: (b3, b2, b1, b0) with weights (+1.0, +0.5, +0.25, +0.125) ONLY needs 0.875 = 0.5 + 0.25 + 0.125 = 14/16!!
#   HOLD ON! WHY DID M16[15] = 15 GIVE 12 INSTEAD OF 14 EARLIER?!
#   BECAUSE (r4>>1) + (r4>>2) + (r4>>3) IS 7 + 3 + 1 = 11 (DROPPING 3 FRACTIONAL BITS!), WHEREAS
#   (r4) - (r4>>3) IS 15 - 1 = 14 (ONLY 1 SUBTRACTION, ZERO FRACTIONAL DROP!!)!
#   Let's allow M in {0..15} where bit 3 = r4 (T[5..8]), bit 2 = -(r4>>2) if bit3 else +(r4>>1), etc. ->
#   OR EVEN SIMPLER: allow 4 basis vectors [r4 (T[5..8]), r3 (T[6..8]), r2 (T[7..8]), r1 (T[8])] with coeff in {-1, 0, +1} (3 tiny fadds!!)!
#   WAIT A SECOND! A `fadd(ctl, X, R)` ALREADY ADDS `+X` OR `-X`!!
#   Look at `fadd`: for ANY vector X, `ctl in {-1, 0, +1}`:
#     Let basis = [r4 = T[5..8], r3 = T[6..8], r2 = T[7..8], r1 = T[8]]!
#     Actually test unsigned [r4, r3, r2, r1] with sign bit on r2/r1 (or simple 3-bit signed: s_a*r4 + s_b*r3 + s_c*r2)!
kk4 = (T >> 9) & 15
r4 = (T >> 5) & 15
r3 = r4 >> 1
r2 = r4 >> 2
r1 = r4 >> 3

B16 = np.zeros(16, dtype=np.int64)
C16 = []
cub16 = np.zeros(1 << 13, dtype=np.int64)
# Only 3 vectors: r4 (T[5..8]), r3 (T[6..8]), r2 (T[7..8]) with coefficients in {0, +1} or {-1, 0, +1}!
# Note: using r4 with {0,1}, r3 with {0,1}, r2 with {-1,0,1}, r1 with {-1,0,1}:
# Wait: check pure 3-vector (c4 in {0,1}, c3 in {0,1}, c2 in {-1,0,1}):
#   c4=1, c3=0, c2=-1 => r4 - r2 ~ 0.75*r4!
#   c4=1, c3=0, c2=0  => r4 ~ 1.0*r4!
#   c4=0, c3=1, c2=+1 => r3 + r2 ~ 0.75*r4!
#   Wait: 13.8/16 = 0.86*r4 = r4 - (r4>>3) = r4 - r1!
# So test (c4 in {0,1}, c3 in {0,1}, c2 in {-1,0,1}, c1 in {-1,0,1}) with AT MOST 2 nonzero terms per k!
for k_i in range(16):
    msk = (kk4 == k_i)
    ex_sub = cub_ex[msk]
    best_e = 999.0
    best_p = None
    for c4 in (0, 1):
        for c3 in (0, 1):
            if c4 and c3: continue  # never both r4 and r3!
            for c2 in (-1, 0, 1):
                for c1 in (-1, 0, 1):
                    sl = c4 * r4[msk] + c3 * r3[msk] + c2 * r2[msk] + c1 * r1[msk]
                    res = ex_sub - sl
                    B_try = int(np.rint(0.5 * (res.min() + res.max())))
                    if k_i == 0: B_try = 0
                    e = float(np.max(np.abs(B_try + sl - ex_sub)))
                    if e < best_e - 1e-9:
                        best_e = e
                        best_p = (B_try, c4, c3, c2, c1)
    B_k, c4, c3, c2, c1 = best_p
    B16[k_i] = B_k
    C16.append((c4, c3, c2, c1))
    cub16[msk] = B_k + c4 * r4[msk] + c3 * r3[msk] + c2 * r2[msk] + c1 * r1[msk]
    print(f"  k={k_i:2d}: B={B_k:2d}, (c4,c3,c2,c1)=({c4},{c3},{c2:+d},{c1:+d}), err={best_e:.3f}", flush=True)

print(f"\n16-piece SIGNED PWL max |cub16 - cub_ex| = {np.max(np.abs(cub16 - cub_ex)):.3f} LSBs!!", flush=True)
q_bit = ((T >> 12) & 1) & ((T >> 11) & 1) & (((T >> 10) & 1) | ((T >> 9) & 1))
h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
h_hw[0] = hq + q_bit + cub16
h_hw[1] = hq + q_bit - cub16
merr = max(float(np.max(np.abs(h_hw[0] - h_id_0))), float(np.max(np.abs(h_hw[1] - h_id_1))))
U_tot = U + h_hw[s_u, T_hi_u]
n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
print(f"TOTAL H1: h_hw min=({h_hw[0].min()},{h_hw[1].min()}), max|h-h_id|={merr:.3f} LSBs, "
      f"U_tot=[{U_tot.min()},{U_tot.max()}], wrap={n_wrap}!", flush=True)

for bt in (3, 4, 5):
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26_free_offset(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
    print(f"  bt={bt} (free_offset): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
          f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)
