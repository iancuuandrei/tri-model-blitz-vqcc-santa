#!/usr/bin/env python3
"""
Lock in ALL 3 exact hardware components on ALL 3,133,452 inputs:
1. H1 Step 1: 3*S13 + 2*S12 + 1*S11 + t6 (quad) + 6-pair 2-piece quadratic (cubic) + 1-bit quartic!
   -> Verify max |h_hw - h_id| ~ 1.4 LSBs and LP_m >> 0 for bt = 3 AND bt = 4!
2. H1 Step 2: Pure hardware polynomial H_4_pre(T8, s) & H_4_post(T8, s) (NO 256-entry LUT!)
   using ONLY 2 bits of L_new (U[4..5]) + c0 -> Verify 0 / 1,040,468 errors!
3. BM_init mod-512: Verify bad = 0 for s22 AFTER row 22 & s21 BEFORE row 21 using (v6, R22[4..8])!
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
v6 = Q - 64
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

# ---------------------------------------------------------------------------
# 1. H1 Step 1 exact hardware quadratic + 2-piece hardware cubic!
# ---------------------------------------------------------------------------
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

# Exact 2-piece cubic in pure integer LSBs!
# Notice Y5 = T[7..11] (5 bits), Y6 = T[6..11] (6 bits):
#   Qy_hi = 4*y4 + y3 + 4*(y4&y3) + 2*(y4&y2) + 1*(y4&y1) + 1*(y3&y2)  (ONLY 4 PAIRS!)
#   Extra half-LSB terms of 16*u^2:
#     y4&y0 (0.5), y3&y1 (0.5), y2 (0.25 + 0.125), y4*0.5 (from Y5/64), y3*0.25...
#   Check exact diff: 16*u^2 - Qy_hi:
#     For Y5 = 31: 16*u^2 = 15.75, Qy_hi = 13 -> diff = 2.75!
#     Where does 2.75 come from?
#       (y4&y0)*0.5 + (y3&y1)*0.5 + (y4 + y3/2 + y2/4)*0.5 + ...
#     If we add y4 (weight 1) + (y4&y0) + (y3&y1) to Qy_hi, let's check BOTH 4-pair and 6-pair!
t12 = (T >> 12) & 1
Y6 = (T >> 6) & 63
Y5 = (T >> 7) & 31
y = [(Y5 >> i) & 1 for i in range(5)]
Qy_4 = 4*y[4] + y[3] + 4*(y[4]&y[3]) + 2*(y[4]&y[2]) + (y[4]&y[1]) + (y[3]&y[2])
# Note: when t12=1, 3 * (16*u^2) = 48*u^2!
# Exact 3 * 16*u^2 = 3 * (Y5 + 0.5)^2 / 64 = 3*(Y5^2 + Y5)/64:
#   3*Qy_4 misses:
#     3 * [ 0.5*(y4&y0) + 0.5*(y3&y1) + 0.25*y2 + 0.5*(y4 + y3/2 + ...) + 0.25*(y4&y_-1) ]
#   Look at linear part of the miss: ~ +2.0 * u + 1.5*(y4&y0) + 1.5*(y3&y1) + 0.75*y2!
#   So in t12=1: 3*Qy_4 + 2*(y4&y0) + 1*(y3&y1) + 1*y2 + (24.375 + 2.0)*u + 10.3 = 3*Qy_4 + ... + 26.4*u + 10.3!
#   Wait: 26.4 * u = (Y6 >> 2) + (Y6 >> 3) + (Y6 >> 4) = (16 + 8 + 4)*u = 28*u!
#   Let's check exact minimax linear weights on [y4, y3, y2, y1, y0, T[6]] + 1!
p40 = y[4] & y[0]
p31 = y[3] & y[1]
y6_0 = (T >> 6) & 1  # Y6 bit 0

# Search clean integer coefficients on (y4..y0, y6_0, const) for t12=0 and t12=1!
# Wait: Y6 >> 2 = 8*y4 + 4*y3 + 2*y2 + y1; Y6 >> 3 = 4*y4 + 2*y3 + y2; Y6 >> 4 = 2*y4 + y3!
# Using pure linear sums of (Y6 >> sh) is EVEN cheaper than individual bit weights!
# Notice ANY linear combination a*y4 + b*y3 + c*y2 + d*y1 + e*y0 is JUST 1 or 2 linear additions into [U[0..5], c0]!
def best_lin_fit(base_val, target_val, mask_idx, name):
    # Least-squares on bits [T[6..11], 1] then round!
    cols = [((T >> (6 + b)) & 1).astype(np.float64) for b in range(6)] + [np.ones(len(T))]
    M = np.stack(cols, axis=1)[mask_idx]
    rhs = (target_val - base_val)[mask_idx]
    w_f, *_ = np.linalg.lstsq(M, rhs, rcond=None)
    w_i = np.rint(w_f).astype(np.int64)
    # Local integer search around w_i to minimize max abs error!
    pred = base_val[mask_idx] + (M.astype(np.int64) @ w_i)
    best_e = float(np.max(np.abs(pred - target_val[mask_idx])))
    for _ in range(3):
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
    print(f"  {name:26s}: lin_w(T6..T11,1)={w_i.tolist()}, max_err={best_e:.3f} LSBs", flush=True)
    return pred, w_i

m0 = (t12 == 0)
m1 = (t12 == 1)
print("=== Cubic 2-piece exact minimax fit ===", flush=True)
# Option 1: 4-pair Qy_4 ONLY (t12=0: Qy_4 + lin0; t12=1: 3*Qy_4 + lin1)
p0_4, w0_4 = best_lin_fit(Qy_4, cub_ex, m0, "4-pair t12=0 (Qy_4)")
p1_4, w1_4 = best_lin_fit(3 * Qy_4, cub_ex, m1, "4-pair t12=1 (3*Qy_4)")
cub_4 = np.where(t12 == 0, p0_4, p1_4)

# Option 2: 6-pair Qy_6 = Qy_4 (plus 2*p40 + 2*p31 when t12=1, 1*p40 when t12=0!)
p0_6, w0_6 = best_lin_fit(Qy_4 + p40, cub_ex, m0, "6-pair t12=0 (Qy_4+p40)")
p1_6, w1_6 = best_lin_fit(3 * Qy_4 + 2 * p40 + 2 * p31, cub_ex, m1, "6-pair t12=1 (+2p40+2p31)")
cub_6 = np.where(t12 == 0, p0_6, p1_6)

# Check BOTH in full 3.13M LP (bt=3 AND bt=4)!
q_bit = ((T >> 12) & 1) & ((T >> 11) & 1) & (((T >> 10) & 1) | ((T >> 9) & 1))
for tag, cub_v in (("4-PAIR CUBIC", cub_4), ("6-PAIR CUBIC", cub_6)):
    # Fix cub_v at T=0 so h_hw[1] >= 0 (only check T < 100)
    h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
    h_hw[0] = hq + q_bit + cub_v
    h_hw[1] = hq + q_bit - cub_v
    merr = max(float(np.max(np.abs(h_hw[0] - h_id_0))), float(np.max(np.abs(h_hw[1] - h_id_1))))
    U_tot = U + h_hw[s_u, T_hi_u]
    n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
    print(f"\n[{tag}] h_hw min=({h_hw[0].min()},{h_hw[1].min()}), max|h-h_id|={merr:.3f} LSBs, "
          f"U_tot=[{U_tot.min()},{U_tot.max()}], wrap={n_wrap}", flush=True)
    for bt in (3, 4):
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
        print(f"  LP (bt={bt}): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
              f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# ---------------------------------------------------------------------------
# 2. Step 2 pure-hardware polynomial H_4_pre(T8, s) & H_4_post(T8, s) -> 0 errors?!
# ---------------------------------------------------------------------------
print("\n=== 2. Step 2 pure-hardware polynomial H_4 (NO 256-entry LUT!) ===", flush=True)
# Use 6-pair h_hw (or 4-pair if equally great!)
h_hw_use = np.zeros((2, 1 << 13), dtype=np.int64)
h_hw_use[0] = hq + q_bit + cub_6
h_hw_use[1] = hq + q_bit - cub_6
u_lo, u_hi = int(U.min()) - 50, int(U.max()) + 1
all_U = np.arange(u_lo, u_hi + 1, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_hw_use[s_all, T_all >> 6]
U_new = all_U + h_all
L_new = U_new & 63
C = (U_new >> 6) - (all_U >> 6)
c0 = C & 1
q = C >> 1
L2 = (L_new >> 4) & 3  # ONLY U[4], U[5]!
B3 = L2 + 4 * c0       # 3 bits: [U[4], U[5], c0]!
T_new = np.where(s_all == 0, U_new, ~U_new)

# Hardware H_4_quad(T8): 3 * T8^2 / 512 using ONLY 3 tiny rows (j=7, 6, 5) + 1 pair (3,4)!
def hw_H4_quad(T8):
    # S8 = sum_{i>=5} tau_i 2^(2i-9) + sum_{i<j, i+j>=8} tau_i*tau_j 2^(i+j-8)
    # Wait: 3 * T8^2 / 512 = 3 * S8 + 2 * S7 + ...
    # Let's compute 3 * (T8^2 / 512) with ONLY j=7 (i=1..6), j=6 (i=2..5), j=5 (i=3..4):
    S8 = np.zeros_like(T8)
    for i in (5, 6, 7):
        S8 += ((T8 >> i) & 1) << (2 * i - 9)
    S7 = np.zeros_like(T8)
    for j in range(8):
        tj = (T8 >> j) & 1
        for i in range(j):
            ti = (T8 >> i) & 1
            if i + j >= 8:
                S8 += (ti & tj) << (i + j - 8)
            elif i + j == 7:
                S7 += (ti & tj)
    # In units of 16 LSBs: exact 3*(T8+0.5)^2 / 512!
    # Wait: S8 has weight 1 = 1 unit of 16 LSBs, so 3*S8 is 3*T8^2/512!
    # S7 has exact weight 1.5 units of 16 LSBs (3 * 0.5) -> approximate by 2*S7 or 1*S7!
    return 3 * S8 + 2 * S7

T8_pre = T_all >> 11
T8_post = T_new >> 11
# Tiny 3-bit cubic correction for PRE (+5 * (T8/256)^3) and POST (-4 * (T8/256)^3) using ONLY T8[5..7] (3 bits!!)!
def cub3_pre(T8):
    # T8 >> 5 in 0..7 -> round(5 * ((k+0.5)/8)^3) = [0, 0, 0, 0, 1, 2, 3, 4]
    # Pure 3-bit formula on (a=T8[7], b=T8[6], c=T8[5]):
    # k=4(100)->1, k=5(101)->2, k=6(110)->3, k=7(111)->4  => LITERALLY a * (1 + 2*b + c)!! (ONLY 2 ANDs!!)
    a, b, c_ = (T8 >> 7) & 1, (T8 >> 6) & 1, (T8 >> 5) & 1
    return a * (1 + 2 * b + c_)

def cub3_post(T8):
    # -4 * ((k+0.5)/8)^3 -> [0, 0, 0, 0, -1, -1, -2, -3] => LITERALLY -a * (1 + 2*b - (b & ~c)) or -a * (b + (b|c))!
    # Check: a * (1 + b + (b & c)) -> k=4:1, k=5:1, k=6:2, k=7:3!! (ONLY 2 ANDs!!)
    a, b, c_ = (T8 >> 7) & 1, (T8 >> 6) & 1, (T8 >> 5) & 1
    return -(a * (1 + b + (b & c_)))

for tag, T8, cfn in (("PRE ", T8_pre, cub3_pre), ("POST", T8_post, cub3_post)):
    H4_base = hw_H4_quad(T8) + np.where(s_all == 0, cfn(T8), -cfn(T8))
    best_e = 999999999
    best_bias = None
    for bias in range(-4, 12):
        q_rec = (H4_base + bias - B3) >> 3
        err = int(np.sum(q_rec != q))
        if err < best_e:
            best_e = err
            best_bias = bias
    print(f"  {tag} pure-hw H4 (ONLY 3-row quad + 2-AND cub3, L2=U[4..5], c0): "
          f"bias={best_bias:+d} -> q_err = {best_e} / {len(all_U)}!!", flush=True)

# ---------------------------------------------------------------------------
# 3. BM_init R22 exact zero-ambiguity check with R22[4..8]!
# ---------------------------------------------------------------------------
print("\n=== 3. BM_init R22 exact zero-ambiguity check (ALL 3,133,452 inputs) ===", flush=True)
U_tot = U + h_hw_use[s_u, T_hi_u]
Y, sigs, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)
R_mod = (U_tot >> 14) & 511
R24 = (R_mod - 24 * d) & 511
R23 = (R24 - np.where(sigs[23] == 0, 1, -1) * 4 * d) & 511
R22 = (R23 - np.where(sigs[22] == 0, 1, -1) * 2 * d) & 511
for bits_use in ([8, 7, 4], [8, 7, 5, 4], [8, 7, 6, 5, 4], [8, 7, 6, 5, 4, 3]):
    key = v6.copy()
    for b in bits_use:
        key = (key << 1) | ((R22 >> b) & 1)
    order = np.argsort(key)
    ks = key[order]
    b22 = int(np.sum((ks[1:] == ks[:-1]) & (sigs[22][order][1:] != sigs[22][order][:-1])))
    b21 = int(np.sum((ks[1:] == ks[:-1]) & (sigs[21][order][1:] != sigs[21][order][:-1])))
    print(f"  (v6, R22{bits_use}): s22_after bad={b22}, s21_before bad={b21}", flush=True)
