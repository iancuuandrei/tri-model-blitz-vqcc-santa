#!/usr/bin/env python3
"""
10-second verification of PURE ARITHMETIC replacements for ALL 3 giant Boolean blocks:
  1. H1 Step 2: 5 + ((3*T5^2 + 116) >> 6) [POST] and s-variant [PRE] -> check exact minimal pair formula!
  2. MAIN->END w[24..20]: exact relation between w[20..24] and q_d = floor(2^14 / d) (ONLY 5 rows!)
  3. MAIN->END v[6..1]: exact relation between v7[0..6] and v_y = floor((2^18 / Y_hi - 257) / 2) (ONLY 6 rows!)
  4. BM_init: check exact non-restoring rows 23, 22, 21 using pure arithmetic / minimal SAT (r <= 6)!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X

x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v7 = Q - 128
delta = n - 16 * d * d

s1 = [0, 0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4, 5]
_, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
U = -(v2 + 1) >> 1

T11 = np.arange(1 << 11, dtype=np.int64)
S11 = sum(((T11 >> i) & 1) << (2 * i - 12) for i in range(6, 11))
S10 = np.zeros(1 << 11, dtype=np.int64); S9 = np.zeros(1 << 11, dtype=np.int64)
for j in range(11):
    tj = (T11 >> j) & 1
    for i in range(j):
        ti = (T11 >> i) & 1
        if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
        elif i + j == 10: S10 += (ti & tj)
        elif i + j == 9: S9 += (ti & tj)
hq = (3 * S11 + 2 * S10 + S9 + ((T11 >> 5) & 1) + 1) >> 1
cub5 = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
h_hw = np.stack([hq + cub5[T11 >> 6], np.maximum(hq - cub5[T11 >> 6], 0)], axis=0)
su = (U < 0).astype(np.int64); Tu = np.where(U < 0, ~U, U)
U_tot = U + h_hw[su, Tu >> 7]
Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=5)

print("=== [1] w[20..24] vs PURE INTEGER QUOTIENT q_d = (2^34 // d) >> 20 ===", flush=True)
# Note: Y = (2^34 + 2^8 * U_tot) / d. So w[20..25] = Y >> 20 (6 bits, bit 5 = 1)!
w_hi5 = (Y >> 20) & 31  # 5 bits w[20..24]
w_hi6 = (Y >> 19) & 63  # 6 bits w[19..24]
# Exact quotient of 2^34 / d at bit 20 (i.e. 2^14 / d, range [32..63], 6 bits with bit 5 = 1!):
q_d5 = ((1 << 14) // d) & 31
diff_w = (Y >> 20) - ((1 << 14) // d)
print(f"  (Y >> 20) - (2^14 // d): range=[{diff_w.min()}, {diff_w.max()}], vals={np.unique(diff_w, return_counts=True)}", flush=True)
# Check if w[19] UNIQUELY determines diff_w (in {-1, 0, +1}!) from (d, w[19])!
# Wait: when diff_w == +1 (carry up into bit 20!), w[19] MUST be 0 (because Y just crossed a multiple of 2^20!!)!
# When diff_w == -1 (borrow down from bit 20!), w[19] MUST be 1 (because Y just dipped below a multiple of 2^20!!)!
# CHECK THAT!!
q_d6 = (1 << 15) // d  # exact 2^15 / d (aligned with w[19]!)
diff_w19 = (Y >> 19) - q_d6
print(f"  (Y >> 19) - (2^15 // d): range=[{diff_w19.min()}, {diff_w19.max()}], vals={np.unique(diff_w19, return_counts=True)}", flush=True)
# Even better: check rounding-to-nearest q_near = ((1<<15) + d//2) // d -> (Y >> 19) vs q_near!
q_d6_r = ((1 << 15) + (d >> 1)) // d
d_r = (Y >> 19) - q_d6_r
print(f"  (Y >> 19) - round(2^15/d): range=[{d_r.min()}, {d_r.max()}], vals={np.unique(d_r, return_counts=True)}", flush=True)
# CHECK: if |((Y >> 19) - q_d6_r)| <= 1 ALWAYS, then:
#   - if (Y >> 19) == q_d6_r:     w[19] == q_d6_r[0], and w[20..24] == q_d6_r[1..5]!!
#   - if (Y >> 19) == q_d6_r + 1: w[19] != q_d6_r[0]!
#   - if (Y >> 19) == q_d6_r - 1: w[19] != q_d6_r[0]!
# Wait: check if for EVERY d, `diff_w` is in {0, +1} or {0, -1} (ONLY ONE DIRECTION per d, determined by `(1<<15) % d`!!)!
# Look: (2^15) / d = q_d6 + frac, where frac = ((1<<15) % d) / d in (0, 1).
#   - If frac < 0.5: Y/2^19 = q_d6 + frac +- 0.26 -> NEVER reaches q_d6 + 1! ONLY {q_d6 - 1, q_d6}!!
#   - If frac >= 0.5: Y/2^19 = q_d6 + frac +- 0.26 -> NEVER reaches q_d6 - 1! ONLY {q_d6, q_d6 + 1}!!
# WAIT A SECOND!! CHECK THAT!!
rem_15 = (1 << 15) % d
# Round-to-nearest q_near = q_d6 + (2*rem_15 >= d)
# Wait: |2^8 * U_tot / (2^19 * d)| <= 272821 / (2048 * 257) = 0.518!
# Check the exact signed error (Y/2^19 - 2^15/d):
err_19 = (Y.astype(np.float64) / (1 << 19)) - (32768.0 / d.astype(np.float64))
print(f"  Y/2^19 - 2^15/d: range=[{err_19.min():.4f}, {err_19.max():.4f}]!", flush=True)
# Check how many bits of `Y` (e.g. w[19] alone!) determine `(Y >> 20) - (2^14 // d)`?
# Wait: we ALREADY know w[20..24] is uniquely determined by (d, w[19])!
# Check how many d values EVER have diff_w != 0, and whether diff_w is ONLY in {0, +1} or {0, -1} for each d!
bad_both = 0
n_pos = 0; n_neg = 0
for vv in range(128):
    vals = np.unique(diff_w[v7 == vv])
    if 1 in vals and -1 in vals: bad_both += 1
    if 1 in vals: n_pos += 1
    if -1 in vals: n_neg += 1
print(f"  Over 128 v7: n_pos={n_pos}, n_neg={n_neg}, both_+1_and_-1={bad_both}!!", flush=True)

print("\n=== [2] v7[1..6] vs PURE INTEGER QUOTIENT v_y = floor((2^18 / Y_hi - 257)/2) ===", flush=True)
for sh_y in (17, 16, 15):
    Y_hi = Y >> sh_y  # (26 - sh_y) bits!
    num = 1 << (34 - sh_y)
    # Try d_est = num // Y_hi (or rounded)
    d_est = (num + (Y_hi >> 1)) // Y_hi
    # Round d_est to odd integer of SAME parity as v7[0]!! (i.e. d = 257 + 2*v0 + 4*v_hi!)
    # WAIT A SECOND!! STOP!! READ THAT LINE!!
    # d = 257 + 2*v0 + 4 * v_hi  (where v_hi = v7 >> 1 in 0..63!!)
    # Since we ALREADY KNOW v0 = v7[0], `d_true` lies on a grid of step **4**: {257 + 2*v0 + 4*k}!!
    # Check: `(d_true - (257 + 2*v0)) / 4` vs `round((num / Y_hi - 257 - 2*v0) / 4)`!!
    v0 = v7 & 1
    v_hi_true = v7 >> 1
    # Exact floating-point est: (2^34 / Y - 257 - 2*v0) / 4
    # Integer est using ONLY Y_hi:
    v_hi_est = ((num // Y_hi) - 257 - 2 * v0 + 2) >> 2
    err_v = v_hi_true - v_hi_est
    print(f"  sh_y={sh_y} (Y[{sh_y}..25], {26-sh_y}b): v_hi_true - v_hi_est: range=[{err_v.min()}, {err_v.max()}], "
          f"EXACT={(err_v==0).sum()}/{len(x)} ({100*np.mean(err_v==0):.4f}%)!", flush=True)
    # Check with exact (2^34 // Y_hi_shifted) rounded to nearest 4:
    # Even better: check rounding bias `bias` in -4..+4!
    best_e = (len(x), 0)
    for bias in range(-4, 8):
        ve = (((num + (Y_hi >> 1)) // Y_hi) - 257 - 2 * v0 + bias) >> 2
        ne = int(np.sum(ve != v_hi_true))
        if ne < best_e[0]: best_e = (ne, bias)
    print(f"    with optimal bias={best_e[1]}: mismatches = {best_e[0]} / {len(x)}!!", flush=True)
