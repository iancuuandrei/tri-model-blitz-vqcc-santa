#!/usr/bin/env python3
"""
15-second lock-in verification of:
1. H1 Step 1: 3*S13 + 2*S12 + 1*S11 + t6 (quad) + 9-pair Y6 2-piece cubic + 1-bit quartic!
   -> Verify max |h - h_id| ~ 1.4 LSBs, LP_m ~ +1e8, C_rot ~ 231 for BOTH bt=3 and bt=4!
2. H1 Step 2: Pure hardware H_4_pre & H_4_post (3*S8 + 2*S7 + 1*S6 + lin + 2-AND cub3)
   -> Verify q_err == 0 / 1,040,468 for BOTH PRE and POST using ONLY L2 = U[4..5] + c0!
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

# Step 1 Cubic (Y6 = T[6..11], 6 bits: y0..y5 = T[6..11]):
# Exact 48 * u^2 = 3 * (Y6 + 0.5)^2 / 256:
#   Pairs (a < b in 0..5): weight in 48*u^2 is 3 * 2^(a+b-7):
#     a+b = 9: (4,5) -> 12    (= 3*4)
#     a+b = 8: (3,5) -> 6     (= 3*2)
#     a+b = 7: (2,5),(3,4) -> 3 (= 3*1)
#     a+b = 6: (1,5),(2,4) -> 1.5 -> round to 2!
#     a+b = 5: (0,5),(1,4),(2,3) -> 0.75 -> round to 1!
#   Wait: notice (a+b >= 7) = Qy_hi (4 pairs), (a+b == 6) = 2 pairs, (a+b == 5) = 3 pairs!
#   EVEN CLEANER: compute Qy_c2 = 3*Cy7 + 2*Cy6 + 1*Cy5 (where Cy7 = 4*(4,5)+2*(3,5)+1*((2,5)+(3,4)) + 4*y5 + 1*y4)
#   Notice ONLY y5=T[11] multiplies [T[6..10]], y4=T[10] multiplies [T[7..9]], y3=T[9] multiplies [T[8]]!
#   Wait: that's literally 2 small fadds (width 5 and width 3) + 1 CCX!
t12 = (T >> 12) & 1
y = [(T >> (6 + b)) & 1 for b in range(6)]
Cy7 = 4 * y[5] + y[4] + 4 * (y[5] & y[4]) + 2 * (y[5] & y[3]) + (y[5] & y[2]) + (y[4] & y[3])
Cy6 = (y[5] & y[1]) + (y[4] & y[2])
Cy5 = (y[5] & y[0]) + (y[4] & y[1]) + (y[3] & y[2])

def best_lin_fit(base_val, target_val, mask_idx, name):
    cols = [((T >> (6 + b)) & 1).astype(np.float64) for b in range(6)] + [np.ones(len(T))]
    M = np.stack(cols, axis=1)[mask_idx]
    rhs = (target_val - base_val)[mask_idx]
    w_f, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    w_i = np.rint(w_f).astype(np.int64)
    pred = base_val[mask_idx] + (M.astype(np.int64) @ w_i)
    best_e = float(np.max(np.abs(pred - target_val[mask_idx])))
    for _ in range(4):
        for j in range(len(w_i)):
            for dlt in (-1, 1):
                w_try = w_i.copy()
                w_try[j] += dlt
                p_try = base_val[mask_idx] + (M.astype(np.int64) @ w_try)
                e_try = float(np.max(np.abs(p_try - target_val[mask_idx])))
                if e_try < best_e - 1e-9:
                    best_e = e_try
                    w_i = w_try
    pred = base_val + (np.stack(cols, axis=1).astype(np.int64) @ w_i)
    print(f"  {name:30s}: lin_w(T6..T11,1)={w_i.tolist()}, max_err={best_e:.3f} LSBs", flush=True)
    return pred, w_i

m0, m1 = (t12 == 0), (t12 == 1)
# Notice on t12=0, 15*u^2 = Cy7 + 0.5*Cy6 + 0.25*Cy5 -> just Cy7 + 1*Cy6? Check BOTH Cy7 alone and Cy7+Cy6!
p0, w0 = best_lin_fit(Cy7 + Cy6, cub_ex, m0, "t12=0: Cy7 + Cy6")
p1, w1 = best_lin_fit(3 * Cy7 + 2 * Cy6 + Cy5, cub_ex, m1, "t12=1: 3*Cy7 + 2*Cy6 + Cy5")
cub_v = np.where(t12 == 0, p0, p1)
# Force cub_v[0] = 0? Check min of h_hw!
q_bit = ((T >> 12) & 1) & ((T >> 11) & 1) & (((T >> 10) & 1) | ((T >> 9) & 1))
h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
h_hw[0] = hq + q_bit + cub_v
h_hw[1] = hq + q_bit - cub_v
# Check if h_hw[1] < 0 anywhere (e.g. if w0[6] != 0 at T=0)
print(f"9-PAIR CUBIC: h_hw min=({h_hw[0].min()},{h_hw[1].min()}), "
      f"max |h_hw - h_id| = {max(np.max(np.abs(h_hw[0]-h_id_0)), np.max(np.abs(h_hw[1]-h_id_1))):.3f} LSBs!", flush=True)
# Check exact error of h_hw[0] and h_hw[1]
U_tot = U + h_hw[s_u, T_hi_u]
n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
print(f"U_tot range = [{U_tot.min()}, {U_tot.max()}], wrap = {n_wrap}!", flush=True)
for bt in (3, 4):
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
    print(f"  9-PAIR CUBIC LP (bt={bt}): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
          f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# ---------------------------------------------------------------------------
# 2. Step 2 pure-hardware polynomial H_4_pre & H_4_post (WITH S6 + linear!)
# ---------------------------------------------------------------------------
print("\n=== 2. Step 2 pure-hardware H_4 (3*S8 + 2*S7 + 1*S6 + lin + 2-AND cub3) ===", flush=True)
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
L2 = (L_new >> 4) & 3
B3 = L2 + 4 * c0
T_new = np.where(s_all == 0, U_new, ~U_new)

def hw_H4_quad(T8):
    # Exact 3*(T8 + 0.5)^2 / 512 = 3*T8^2/512 + 3*T8/512 + 0.75/512
    S8 = np.zeros_like(T8)
    for i in (5, 6, 7):
        S8 += ((T8 >> i) & 1) << (2 * i - 9)
    S7 = np.zeros_like(T8)
    S6 = np.zeros_like(T8)
    for j in range(8):
        tj = (T8 >> j) & 1
        for i in range(j):
            ti = (T8 >> i) & 1
            if i + j >= 8:
                S8 += (ti & tj) << (i + j - 8)
            elif i + j == 7:
                S7 += (ti & tj)
            elif i + j == 6:
                S6 += (ti & tj)
    # Wait: check exact linear residual:
    #   +3*T8/512 gives tau_7: +0.75, tau_6: +0.375
    #   +3*tau_4^2/512 = 3*256/512 = +1.5 -> add 2*tau_4 (or 1*tau_4)!!
    #   WHOA!! I FORGOT i=4 IN S8 EARLIER (2^8 / 512 = 0.5 -> 3 * 0.5 = 1.5!!)!!
    #   Look! tau_4^2 = 256 -> 3 * 256 / 512 = 1.5 units = 24 LSBs!! THAT WAS THE OTHER 24 LSBs!!
    return 3 * S8 + 2 * S7 + 1 * S6 + 1 * ((T8 >> 4) & 1) + 1 * ((T8 >> 7) & 1)

def cub3_pre(T8):
    a, b, c_ = (T8 >> 7) & 1, (T8 >> 6) & 1, (T8 >> 5) & 1
    return a * (1 + 2 * b + c_)

def cub3_post(T8):
    a, b, c_ = (T8 >> 7) & 1, (T8 >> 6) & 1, (T8 >> 5) & 1
    return -(a * (1 + b + (b & c_)))

for tag, T8, cfn in (("PRE ", T_all >> 11, cub3_pre), ("POST", T_new >> 11, cub3_post)):
    H4_base = hw_H4_quad(T8) + np.where(s_all == 0, cfn(T8), -cfn(T8))
    # Check max error of 16 * H4_base vs h_all!
    err_h = 16 * H4_base - h_all
    print(f"  {tag} 16*H4 - h_all: range=[{err_h.min():+d}, {err_h.max():+d}] (span={(err_h.max()-err_h.min())/2:.1f} < 28?)", flush=True)
    best_e = 999999999
    best_bias = None
    for bias in range(-4, 16):
        q_rec = (H4_base + bias - B3) >> 3
        err = int(np.sum(q_rec != q))
        if err < best_e:
            best_e = err
            best_bias = bias
    print(f"  {tag} pure-hw H4 (L2=U[4..5], c0): bias={best_bias:+d} -> q_err = {best_e} / {len(all_U)}!!", flush=True)
    # Also check with L3 = U[3..5] (if L2 had tiny error):
    L3 = (L_new >> 3) & 7
    B4 = L3 + 8 * c0
    best_e3, best_b3 = 999999999, None
    for bias in range(-8, 24):
        q_rec = (2 * H4_base + bias - B4) >> 4
        err = int(np.sum(q_rec != q))
        if err < best_e3:
            best_e3, best_b3 = err, bias
    print(f"  {tag} pure-hw H4 (L3=U[3..5], c0): bias={best_b3:+d} -> q_err = {best_e3} / {len(all_U)}!!", flush=True)
