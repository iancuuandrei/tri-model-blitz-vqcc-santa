#!/usr/bin/env python3
"""
Fix Qy bit-weight bug and lock in exact ultra-cheap 4-pair hardware cubic H1(m=6)
+ exact BM_init mod-512 signs (checking R22[6..8]) + exact Step 2 polynomial h_est!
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

# Exact hardware quadratic hq = (3*S13 + 2*S12 + 1*S11 + t6 + 1) >> 1 (max err 0.954 LSBs!)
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

# Exact 2-piece hardware quadratic for 80 * x^3!
# Let t12 = T[12], Y6 = T[6..11] (6 bits, 0..63), so u = (Y6 + 0.5) / 64 in [0, 1).
# Exact 2-piece Chebyshev fit:
#   t12=0: 15 * u^2 - 5.625 * u + 0.3125
#   t12=1: 45 * u^2 + 24.375 * u + 10.3125
# Notice:
#   16 * u^2 = (Y6 + 0.5)^2 / 256!
#   Using Y5 = T[7..11] (5 bits, 0..31):
#     16 * u^2 = (Y5 + 0.5)^2 / 64 = (Y5^2 + Y5 + 0.25) / 64!
#     In integer: Qy = sum_{a=3,4} y_a * 2^(2a-6) + sum_{a<b, a+b>=5} y_a*y_b * 2^(a+b-5)
#     Wait: Y5 = 16*y4 + 8*y3 + 4*y2 + 2*y1 + y0!
#     Check Y5^2 / 64:
#       y4^2: 256 / 64 = 4  (2^(2*4-6) = 4)
#       y3^2:  64 / 64 = 1  (2^(2*3-6) = 1)
#       y4*y3: 2*128 / 64 = 4  (2^(4+3-5) = 4)
#       y4*y2: 2*64  / 64 = 2  (2^(4+2-5) = 2)
#       y4*y1: 2*32  / 64 = 1  (2^(4+1-5) = 1)
#       y3*y2: 2*32  / 64 = 1  (2^(3+2-5) = 1)
#       y4*y0: 2*16  / 64 = 0.5!
#       y3*y1: 2*16  / 64 = 0.5!
#     For Y5 = 31: exact (31.5)^2 / 64 = 15.504, while Qy above gave 4+1+4+2+1+1 = 13 (missing 2.5)!
#     Because we dropped (y4&y0) [0.5], (y3&y1) [0.5], y2^2 [0.25], AND Y5/64 [0.5]!
#     Let's compute EXACT 15 * u^2 in HALF-UNITS (30 * u^2 ~ 32 * u^2 - 2 * u^2):
#       Qy2 = (Y5^2) >> 5 = 32 * u^2 (in half-units, i.e., 16 * u^2 with 0.5 LSB resolution!):
#         y4: 8, y3: 2, y2: 0.5
#         (4,3): 8, (4,2): 4, (4,1): 2, (3,2): 2, (4,0): 1, (3,1): 1  (ONLY 6 PAIRS!!)!
#     WAIT A SECOND! Check Qy_exact = (Y5^2) >> 5 (HALF-UNITS of 16*u^2):
#       t12=0: (Qy2 + 1) >> 1 - (Y6 >> 3)          ~ 16*u^2 - 8*u  (target 15*u^2 - 5.625*u) -> Wait!
#       At u=1: 16 - 8 = 8 vs 15 - 5.625 = 9.375! Better: -6*u = -(Y6 >> 3) + (Y6 >> 5)!
#     Wait: EVEN BETTER: look at `Qy2 = (Y5^2) >> 5` (only 6 pairs!) -> `3 * Qy2` for `t12=1` = `96 * u^2` half-units = `48 * u^2` LSBs!
#     Compare `48 * u^2` vs `45 * u^2 + 24.375 * u + 10.3125`:
#       diff = `-3 * u^2 + 24.375 * u + 10.3125` ~ **`21.375 * u + 10.6`!!**
#       Check `max |(-3*u^2 + 24.375*u + 10.3125) - (21.375*u + 10.7)|` on `u in [0, 1]`:
#       `-3*u^2 + 3*u - 0.375` has max `0.375` LSBs!!
#     OH!! MY!! GOD!! `48*u^2 + 21.375*u + 10.7` MATCHES `45*u^2 + 24.375*u + 10.3125` TO `±0.375` LSBs!!
#     AND `21.375 * u` IS LITERALLY **`(16 + 4 + 1) * u` = `(Y6 >> 2) + (Y6 >> 4) + (Y6 >> 6)`**!
#     AND for `t12=0`: `16*u^2 - 6.625*u + 0.44` matches `15*u^2 - 5.625*u + 0.31` to `±0.125` LSBs!
#     AND `-6.625 * u` IS LITERALLY **`-(8 - 1) * u` = `-(Y6 >> 3) + (Y6 >> 6)`**!
t12 = (T >> 12) & 1
Y6 = (T >> 6) & 63
Y5 = (T >> 7) & 31

# Qy2 = floor((Y5^2 + Y5) / 32) using ONLY 6 pairs of Y5 = T[7..11]!
Qy2 = np.zeros(1 << 13, dtype=np.int64)
# Diagonal: y4->8, y3->2, y2->1 (includes y4/2 + y3/4 linear bias!)
Qy2 += 8 * ((Y5 >> 4) & 1) + 2 * ((Y5 >> 3) & 1) + 1 * ((Y5 >> 2) & 1)
for b in range(5):
    yb = (Y5 >> b) & 1
    for a in range(b):
        if a + b >= 4:
            Qy2 += (((Y5 >> a) & 1) & yb) << (a + b - 4)
# Check Qy2/2 vs 16*u^2!
u = (Y6.astype(np.float64) + 0.5) / 64.0
print(f"Qy2/2 vs 16*u^2: range [{(Qy2/2.0 - 16*u**2).min():+.3f}, {(Qy2/2.0 - 16*u**2).max():+.3f}]", flush=True)

# Check cub_hw in half-units (so cub_hw = (cub2 + 1) >> 1, or directly integer!):
# Wait: in integer LSBs directly (NO guard wire needed for cub!):
#   t12=0: (Qy2 >> 1) - (Y6 >> 3) + (Y6 >> 5)           [Wait: at Y6=0..7, Qy2=0, Y6>>3=0 -> cub=0!]
#   t12=1: ((3 * Qy2 + 1) >> 1) + (Y6 >> 2) + (Y6 >> 4) + 11
# Wait: check pure integer `Qy_int` without `(3*Qy2)>>1`:
#   Notice Qy2 = 2 * Qy_hi + Qy_bit0!
#   So (Qy2 >> 1) = Qy_hi, and (3 * Qy2) >> 1 = 3 * Qy_hi + Qy_bit0 + (Qy_bit0 >> 1)!
#   Wait: Qy_bit0 = (y4 & y0) ^ (y3 & y1) ^ y2!
#   Even simpler: test BOTH `(3*Qy2 + 1) >> 1` (merged into R BEFORE Gd is erased — WAIT A SECOND!!
#   IF WE PUT `cub_hw` *BEFORE* `Gd` IS ERASED, `Gd` IS STILL PURE DEGREE-2?!
#   CHECK! In `t12=1`, `3 * Qy2` has bit 0 = `Qy2[0] = (y4&y0) ^ (y3&y1) ^ y2` — multiplied by `t12` -> degree 3!
#   So keep `cub_hw` AFTER `Gd` is erased (pure integer LSBs in `[U[0..5], c0]`!)!
#   Let's check exact integer LSBs `Qy_hi` + `Qy_b0`:
#     t12=0: Qy_hi + c0_k - (Y6 >> 3)
#     t12=1: 3*Qy_hi + Qy_b0_terms + c1_k + (Y6 >> 2) + (Y6 >> 4)
#   Wait: Qy_b0_terms = (y4&y0) + (y3&y1) + y2 (each weight 1 in Qy2 -> 1.5 LSBs when t12=1, 0.5 LSB when t12=0)!
Qy_hi = np.zeros(1 << 13, dtype=np.int64)
Qy_hi += 4 * ((Y5 >> 4) & 1) + 1 * ((Y5 >> 3) & 1)
for b in range(5):
    yb = (Y5 >> b) & 1
    for a in range(b):
        if a + b >= 5:
            Qy_hi += (((Y5 >> a) & 1) & yb) << (a + b - 5)
# Extra half-LSB pairs (a+b == 4): (4,0) and (3,1) + y2 (y2=T[9])
# Wait: for t12=1, each pair (a+b==4) has weight 1.5 LSBs -> round to 2 (or 1)!
# Even better: check `Qy_full = Qy_hi + ((y4&y0) + (y3&y1) + y2) >> 1` vs simple `Qy_hi + y4&y0 + y3&y1`!
# Actually, let's test the clean exact formula:
#   cub0 = Qy_hi - (Y6 >> 3) + (Y6 >> 5) + ((Y5 >> 2) & 1)  # Wait: test small variants!
p40 = ((Y5 >> 4) & 1) & ((Y5 >> 0) & 1)
p31 = ((Y5 >> 3) & 1) & ((Y5 >> 1) & 1)
y2  = (Y5 >> 2) & 1

for tag, c0_v, c1_v in (
    ("A: Qy_hi only (4 pairs!)",
     Qy_hi - (Y6 >> 3) + (Y6 >> 4),
     3 * Qy_hi + (Y6 >> 2) + (Y6 >> 3) + 10),
    ("B: Qy_hi + p40 + p31 (6 pairs!)",
     Qy_hi + p40 - (Y6 >> 3) + (Y6 >> 5),
     3 * Qy_hi + 2 * p40 + 2 * p31 + y2 + (Y6 >> 2) + (Y6 >> 4) + 11),
    ("C: (Qy2+1)>>1 & (3*Qy2+1)>>1 (6 pairs, half-unit)",
     (Qy2 + 1) >> 1 - (Y6 >> 3) + (Y6 >> 5),
     ((3 * Qy2 + 1) >> 1) + (Y6 >> 2) + (Y6 >> 4) + 10),
    ("D: exact 3*Qy_hi + 1*(p40+p31+y2) (pure integer, 6 pairs!)",
     Qy_hi - (Y6 >> 3) + (Y6 >> 4),
     3 * Qy_hi + 2 * p40 + p31 + y2 + (Y6 >> 2) + (Y6 >> 4) + 11),
):
    cub_v = np.where(t12 == 0, c0_v, c1_v)
    ec = cub_v.astype(np.float64) - cub_ex
    print(f"\n[{tag}] max |cub - cub_ex| = {np.max(np.abs(ec)):.3f} (range [{ec.min():+.3f}, {ec.max():+.3f}])", flush=True)
    # Test with hq + quartic
    q_bit = ((T >> 12) & 1) & ((T >> 11) & 1) & (((T >> 10) & 1) | ((T >> 9) & 1))
    h_hw = np.zeros((2, 1 << 13), dtype=np.int64)
    h_hw[0] = hq + q_bit + cub_v
    h_hw[1] = hq + q_bit - cub_v
    # Ensure h_hw >= 0 (only check min)
    merr = max(float(np.max(np.abs(h_hw[0] - h_id_0))), float(np.max(np.abs(h_hw[1] - h_id_1))))
    U_tot = U + h_hw[s_u, T_hi_u]
    n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
    print(f"  h_hw min=({h_hw[0].min()},{h_hw[1].min()}), max|h-h_id|={merr:.3f} LSBs, U_tot=[{U_tot.min()},{U_tot.max()}], wrap={n_wrap}", flush=True)
    if merr < 2.2 and n_wrap == 0:
        for bt in (3, 4):
            Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
            lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
            print(f"  LP (bt={bt}): raw={lp['raw_worst_ratio']:.3f}x, LP_m={lp['final_margin']:+.3e} "
                  f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C_rot={lp['c_rot']:.2f}", flush=True)

# Quick check of BM_init R22 with (v6, R22[7], R22[8]) and (v6, R22[6..8])!
print("\n=== BM_init R22 fix check ===", flush=True)
# Use last U_tot
Y, sigs, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)
R_mod = (U_tot >> 14) & 511
R24 = (R_mod - 24 * d) & 511
R23 = (R24 - np.where(sigs[23] == 0, 1, -1) * 4 * d) & 511
R22 = (R23 - np.where(sigs[22] == 0, 1, -1) * 2 * d) & 511
for nb in (2, 3, 4):
    top = (R22 >> (9 - nb)) & ((1 << nb) - 1)
    key = (v6 << nb) | top
    order = np.argsort(key)
    ks = key[order]
    for nm, arr in (("s22 AFTER row 22", sigs[22]), ("s21 BEFORE row 21", sigs[21])):
        ts = arr[order]
        bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
        print(f"  {nm} from (v6, R22[{9-nb}..8]): bad = {bad}")
