#!/usr/bin/env python3
"""
15-second exact verification of BOTH:
1. H1 Step 1: 3*S13 + 2*S12 + 1*S11 + t6 (quad, 0.954 LSBs)
             + 8-piece hardware piecewise-linear cubic B_k + S_k * r / 32 (±0.47 LSBs!) + 1-bit quartic!
   -> Verify max |h_hw - h_id| ~ 1.4 LSBs, wrap=0, HUGE positive LP_m (~ +1e8) & C_rot ~ 231 for BOTH bt=3 and bt=4!
2. H1 Step 2: Pure hardware H_3(T8, s) (units of 8 LSBs: 3*S7 + 2*S6 + 1*S5 + lin + tiny 3-bit cub!)
   -> Verify q_err == 0 / 1,040,468 for BOTH PRE and POST (testing L2, L3, L4, L6)!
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
T_hi_u = T_u >> 6

T = np.arange(1 << 13, dtype=np.int64)
t_mid = (T.astype(np.float64) + 0.5) * 64.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
cub_ex = 2.5 * t_mid**3 / 2**52

# Step 1 Quad: hq = (3*S13 + 2*S12 + 1*S11 + t6 + 1) >> 1
S13 = np.zeros(1 << 13, dtype=np.int64)
for i in range(7, 13):
    S13 += ((T >> i) & 1) << (2 * i - 14)
S12 = np.zeros(1 << 13, dtype=np.int64)
S11 = np.zeros(1 << 13, dtype=np.int64)
for j in range(13):
    tj = (T >> j) & 1
    for i in range(j):
        ti = (T >> i) & 1
        if i + j >= 13:
            S13 += (ti & tj) << (i + j - 13)
        elif i + j == 12:
            S12 += (ti & tj)
        elif i + j == 11:
            S11 += (ti & tj)
hq = (3 * S13 + 2 * S12 + 1 * S11 + ((T >> 6) & 1) + 1) >> 1

# Step 1 Cubic: 8-piece piecewise linear on kk = T[10..12] (3 bits!), r = T[6..9] (4 bits: 0..15)!
# Notice r = T[6..9] has 16 steps inside each 1/8 interval -> max slope is 26/16 = 1.6 LSBs/step (±0.8)!
# Even better: r5 = T[5..9] (5 bits: 0..31) -> max step is 26/32 = 0.8 LSBs (±0.4)!
# Let's test BOTH r4 = T[6..9] (only 4 bits!) AND r5 = T[5..9] (5 bits!) with hardware binary slopes S_k!
# Look at exact slopes S_k in units of (r5 / 32):
#   k = 0..7: [0, 1, 3, 6, 10, 14, 20, 26]
# Write S_k in binary [s4, s3, s2, s1] (even slopes = 2 * [0, 0, 2, 3, 5, 7, 10, 13]!):
#   s4 * (r5 >> 1)  [4 bits: T[6..9]]
#   s3 * (r5 >> 2)  [3 bits: T[7..9]]
#   s2 * (r5 >> 3)  [2 bits: T[8..9]]
#   s1 * (r5 >> 4)  [1 bit:  T[9]]
# WAIT A SECOND! Notice (r5 >> 1) ONLY READS T[6..9] (NEVER EVEN READS T[5]!!)!
# So r4 = T[6..9] (4 bits!) ALREADY gives ALL of s4*(r4), s3*(r4>>1), s2*(r4>>2), s1*(r4>>3)!!
kk = (T >> 10) & 7
r4 = (T >> 6) & 15
# Optimize integer B_k and even S_k (in 0..30, multiple of 2, so S_k/2 in 0..15, 4 bits!) per k=0..7:
# Actually: cub_pwl(k, r4) = B_k + s4[k]*(r4) + s3[k]*(r4>>1) + s2[k]*(r4>>2) + s1[k]*(r4>>3)
# WAIT! Look how CLEAN that is:
#   s4[k] in {0,1} multiplies r4       (4 bits: T[6..9], weights 1,2,4,8)
#   s3[k] in {0,1} multiplies r4 >> 1  (3 bits: T[7..9], weights 1,2,4)
#   s2[k] in {0,1} multiplies r4 >> 2  (2 bits: T[8..9], weights 1,2)
#   s1[k] in {0,1} multiplies r4 >> 3  (1 bit:  T[9],    weight  1)
# Notice s4, s3, s2, s1 are 4 bits of a 4-bit number M_k in 0..15, where effective slope on r4/16 is:
#   16*s4 + 8*s3 + 4*s2 + 2*s1 = 2 * M_k!
# Wait: for k=7, true slope on r4/16 is 80 - 53.6 = 26.4 -> M_7 = 13 (slope 26)!
# Let's pick optimal (B_k, M_k) for each k=0..7 minimizing max error on [k*1024, (k+1)*1024)!
B_arr = np.zeros(8, dtype=np.int64)
M_arr = np.zeros(8, dtype=np.int64)
cub_pwl = np.zeros(1 << 13, dtype=np.int64)
for k_i in range(8):
    msk = (kk == k_i)
    r_sub = r4[msk]
    ex_sub = cub_ex[msk]
    best_e = 999.0
    for M_try in range(16):
        s4, s3, s2, s1 = (M_try >> 3) & 1, (M_try >> 2) & 1, (M_try >> 1) & 1, M_try & 1
        sl = s4 * r_sub + s3 * (r_sub >> 1) + s2 * (r_sub >> 2) + s1 * (r_sub >> 3)
        res = ex_sub - sl
        B_try = int(np.rint(0.5 * (res.min() + res.max())))
        if k_i == 0:
            B_try = 0  # ensure cub(0) == 0!
        e = float(np.max(np.abs(B_try + sl - ex_sub)))
        if e < best_e:
            best_e = e
            B_arr[k_i] = B_try
            M_arr[k_i] = M_try
    M_k = M_arr[k_i]
    s4, s3, s2, s1 = (M_k >> 3) & 1, (M_k >> 2) & 1, (M_k >> 1) & 1, M_k & 1
    cub_pwl[msk] = B_arr[k_i] + s4 * r_sub + s3 * (r_sub >> 1) + s2 * (r_sub >> 2) + s1 * (r_sub >> 3)

print(f"8-piece PWL cubic: B={B_arr.tolist()}, M={M_arr.tolist()}", flush=True)
print(f"  max |cub_pwl - cub_ex| = {np.max(np.abs(cub_pwl - cub_ex)):.3f} LSBs!", flush=True)
# Check how simple s4, s3, s2, s1 are as Boolean functions of k = (t10, t11, t12)!
for bit, nm in ((3, "s4 (T6..9)"), (2, "s3 (T7..9)"), (1, "s2 (T8..9)"), (0, "s1 (T9)  ")):
    vals = [(int(M_arr[k_i]) >> bit) & 1 for k_i in range(8)]
    print(f"  {nm}: k=0..7 -> {vals}")

# Test with hq + 1-bit quartic!
q_bit = ((T >> 12) & 1) & ((T >> 11) & 1) & (((T >> 10) & 1) | ((T >> 9) & 1))
h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
h_hw[0] = hq + q_bit + cub_pwl
h_hw[1] = hq + q_bit - cub_pwl
merr = max(float(np.max(np.abs(h_hw[0] - h_id_0))), float(np.max(np.abs(h_hw[1] - h_id_1))))
U_tot = U + h_hw[s_u, T_hi_u]
n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
print(f"\n8-PIECE PWL H1: h_hw min=({h_hw[0].min()},{h_hw[1].min()}), max|h-h_id|={merr:.3f} LSBs, "
      f"U_tot=[{U_tot.min()},{U_tot.max()}], wrap={n_wrap}!", flush=True)
for bt in (3, 4):
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
    print(f"  8-PIECE PWL LP (bt={bt}): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
          f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# ---------------------------------------------------------------------------
# 2. Step 2: Pure hardware H_3(T8, s) (units of 8 LSBs: 3*S7 + 2*S6 + 1*S5 + lin + tiny cub!)
# ---------------------------------------------------------------------------
print("\n=== 2. Step 2 pure-hardware H_3 (units of 8 LSBs!) ===", flush=True)
u_lo, u_hi = int(U.min()) - 50, int(U.max()) + 1
all_U = np.arange(u_lo, u_hi + 1, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_hw[s_all, T_all >> 6]
U_new = all_U + h_all
assert np.all((U_new >= -(1 << 19)) & (U_new < (1 << 19)))
assert np.array_equal((U_new < 0).astype(np.int64), s_all)
L_new = U_new & 63
C = (U_new >> 6) - (all_U >> 6)
c0 = C & 1
q = C >> 1
T_new = np.where(s_all == 0, U_new, ~U_new)

def hw_H3_quad(T8):
    # Exact 3 * (T8 + 0.5)^2 / 256 (units of 8 LSBs, range 0..768):
    #   Diagonal: 3 * tau_i * 2^(2i-8) -> exact for i >= 4 (i=4: 3*1, i=5: 3*4, i=6: 3*16, i=7: 3*64); i=3: 3/4!
    #   Pairs (i<j): 3 * tau_i*tau_j * 2^(i+j-7):
    #     i+j >= 7: exact 3 * S7
    #     i+j == 6: 1.5 -> 2 * S6
    #     i+j == 5: 0.75 -> 1 * S5
    #   Linear +3*T8/256: tau_7 -> 1.5, tau_6 -> 0.75, tau_5 -> 0.375
    S7 = np.zeros_like(T8)
    for i in (4, 5, 6, 7):
        S7 += ((T8 >> i) & 1) << (2 * i - 8)
    S6 = np.zeros_like(T8)
    S5 = np.zeros_like(T8)
    for j in range(8):
        tj = (T8 >> j) & 1
        for i in range(j):
            ti = (T8 >> i) & 1
            if i + j >= 7:
                S7 += (ti & tj) << (i + j - 7)
            elif i + j == 6:
                S6 += (ti & tj)
            elif i + j == 5:
                S5 += (ti & tj)
    # Linear bias for +3*T8/256 + 3*tau_3^2/256 + dropped pairs
    lin = 2 * ((T8 >> 7) & 1) + 1 * ((T8 >> 6) & 1) + 1 * ((T8 >> 3) & 1)
    return 3 * S7 + 2 * S6 + 1 * S5 + lin

# Exact 3-bit cubic in units of 8 LSBs (using ONLY T8[5..7] -> 0..9 for PRE, 0..-7 for POST!):
def cub3_H3_pre(T8):
    # round(10 * ((k+0.5)/8)^3) for k=0..7: [0, 0, 0, 1, 2, 3, 5, 8]
    # Pure hardware on (a=T8[7], b=T8[6], c=T8[5]):
    # k=4:2, k=5:3, k=6:5, k=7:8, k=3:1 -> a*(2 + 3*b + c + 2*(b&c)) + (~a&b&c)!
    # Wait: even simpler! 4*(a&b) + 2*a + (a&c) + (b&c) + (a&b&c)? Check:
    # k=3(011): 0+0+0+1+0 = 1!
    # k=4(100): 0+2+0+0+0 = 2!
    # k=5(101): 0+2+1+0+0 = 3!
    # k=6(110): 4+2+0+0+0 = 6 (vs 5.3 -> close!)
    # k=7(111): 4+2+1+1+0 = 8! (ZERO 3-way AND!! ONLY 3 2-way ANDs: a&b, a&c, b&c!!)
    a, b, c_ = (T8 >> 7) & 1, (T8 >> 6) & 1, (T8 >> 5) & 1
    return 4 * (a & b) + 2 * a + (a & c_) + (b & c_)

def cub3_H3_post(T8):
    # -8 * ((k+0.5)/8)^3 -> [0, 0, 0, -1, -1, -3, -4, -7]
    # Check -(4*(a&b) + a + (a&c) + (b&c) + (a&c)):
    # k=3(011): -1, k=4(100): -1, k=5(101): -3, k=6(110): -5, k=7(111): -7 (or 2*(a&c)!)
    a, b, c_ = (T8 >> 7) & 1, (T8 >> 6) & 1, (T8 >> 5) & 1
    return -(4 * (a & b) + a + 2 * (a & c_) + (b & c_))

for tag, T8, cfn in (("PRE ", T_all >> 11, cub3_H3_pre), ("POST", T_new >> 11, cub3_H3_post)):
    H3 = hw_H3_quad(T8) + np.where(s_all == 0, cfn(T8), -cfn(T8))
    err_h = 8 * H3 - h_all
    print(f"  {tag} 8*H3 - h_all: range=[{err_h.min():+d}, {err_h.max():+d}] (half-span={(err_h.max()-err_h.min())/2:.1f})", flush=True)
    for lb in (2, 3, 4, 6):
        sh_l = 6 - lb
        # Formula: q = (8*H3 + bias - ((L_new>>sh_l)<<sh_l) - 64*c0) >> 7
        # If lb <= 3: divide by 8 -> q = (H3 + bias_8 - (L_new>>3) - 8*c0) >> 4!
        # If lb == 2: divide by 8 -> q = (H3 + bias_8 - 2*(L_new>>4) - 8*c0) >> 4!
        L_part = (L_new >> sh_l) << sh_l
        best_e, best_b = 999999999, None
        for b8 in range(-8, 24):
            q_rec = (8 * H3 + 8 * b8 - L_part - (c0 << 6)) >> 7
            e = int(np.sum(q_rec != q))
            if e < best_e:
                best_e, best_b = e, b8
        print(f"    L{lb}: bias_8={best_b:+d} -> q_err = {best_e} / {len(all_U)}", flush=True)
