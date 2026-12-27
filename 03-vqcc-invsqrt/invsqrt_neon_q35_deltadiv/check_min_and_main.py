#!/usr/bin/env python3
"""
15-second check of TRUE minimum-AND counts for:
  1. Theorem B: Q5(v7)[0..4] & q0(v7) (ONLY 7 inputs v7[0..6], 128 rows!) for w[20..24] = Q5(v7) - (~q0(v7) & w[19])!
  2. Direct 4-pair arithmetic H5_post(T5) = 5 + ((3*T5^2 + 116) >> 6) and H5_pre(s, T5) on W6 = [~B3, q[0..2]]!
  3. True min-AND counts (max_and=6) for v6..v3, w24..w22, s23, d23_22, d22_21!
  4. Check v2_ret and v1_ret WITH w[16] included (and check if v[1..6] can be retired via 6-row division using freed wires!)
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
import bool_synth as BS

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

print("=== [1] Verify Theorem B EXACT on ALL 3,133,452 inputs ===", flush=True)
d_128 = 257 + 2 * np.arange(128, dtype=np.int64)
Q6_128 = ((1 << 15) + (d_128 >> 1)) // d_128
Q5_128 = (Q6_128 >> 1) & 31
q0_128 = Q6_128 & 1
w19 = (Y >> 19) & 1
w20_24_pred = (Q5_128[v7] - ((1 - q0_128[v7]) & w19)) & 31
w20_24_true = (Y >> 20) & 31
print(f"  Theorem B mismatches: {int(np.sum(w20_24_pred != w20_24_true))} / {len(x)}!!", flush=True)

# Check minimum-AND count of Q5_128[4..0] and q0_128 (ONLY 7 inputs, 128 rows!)
X7 = np.array([[(vv >> i) & 1 for i in range(7)] for vv in range(128)], dtype=np.uint8)
for name, y_arr in [
    ("Q5[4] (w24)", (Q5_128 >> 4) & 1),
    ("Q5[3] (w23)", (Q5_128 >> 3) & 1),
    ("Q5[2] (w22)", (Q5_128 >> 2) & 1),
    ("Q5[1] (w21)", (Q5_128 >> 1) & 1),
    ("Q5[0] (w20)", Q5_128 & 1),
    ("q0_128     ", q0_128),
]:
    t0 = time.time()
    p = BS.synthesize_min_and(X7, y_arr.astype(np.uint8), max_and=6, conf_budget=15000)
    print(f"  {name}: r = {p['r'] if p else '>6'} [{time.time()-t0:.2f}s]", flush=True)

print("\n=== [2] Check exact min-AND of H5_post = 5 + ((3*T5^2 + 116) >> 6) ===", flush=True)
# Check exact bit expansion of 3*T5^2 + 116 (5-bit T5)!
t5 = np.arange(32, dtype=np.int64)
# Can we approximate (3*T5^2 + 116) >> 6 with ONLY a few pairs?
# Compute exact 3*T5^2 + 116:
# T5^2 = sum t_i 2^{2i} + 2 sum_{i<j} (t_i&t_j) 2^{i+j}
# Weight of each term in (3*T5^2)/64:
#   t4: 12, t3: 3, t2: 0.75, t1: 0.1875, t0: 0.046875
#   (3,4): 12, (2,4): 6, (1,4): 3, (2,3): 3, (0,4): 1.5, (1,3): 1.5, (0,3): 0.75, (1,2): 0.75, ...
# Test dropping terms < 0.75 (only 6 pairs + 2 diags!):
all_U = np.arange(-262140, 260616, dtype=np.int64)
s_a = (all_U < 0).astype(np.int64); T_a = np.where(s_a == 0, all_U, ~all_U)
U_na = all_U + h_hw[s_a, T_a >> 7]
C_a = (U_na >> 7) - (all_U >> 7); c0_a, q_a = C_a & 1, C_a >> 1
B3_a = ((U_na & 127) >> 5) + 4 * c0_a
T5_pre = T_a >> 13; T5_post = (np.where(s_a == 0, U_na, ~U_na)) >> 13

# Test ultra-simple integer formula using ONLY 4 pairs (3,4),(2,4),(1,4),(2,3) + 2 half-pairs (0,4),(1,3)!
tb = [(t5 >> i) & 1 for i in range(5)]
P_hi = 4*tb[4] + 1*tb[3] + 4*(tb[4]&tb[3]) + 2*(tb[4]&tb[2]) + (tb[4]&tb[1]) + (tb[3]&tb[2])
P_half = (tb[4]&tb[0]) + (tb[3]&tb[1])
# Try 3*P_hi + (3*P_half + c_lin*tb[2] + c0) >> 1
for c_lin in (0, 1, 2):
    for c0_ in range(8, 16):
        val = 3 * P_hi + ((3 * P_half + c_lin * tb[2] + c0_) >> 1)
        e_post = int(np.sum(((val[T5_post] - B3_a) >> 3) != q_a))
        e_pre0 = int(np.sum(((val[T5_pre[s_a == 0]] - B3_a[s_a == 0]) >> 3) != q_a[s_a == 0]))
        if e_post == 0 or e_pre0 == 0:
            print(f"  6-pair formula (c_lin={c_lin}, c0={c0_}): err_post={e_post}, err_pre(s=0)={e_pre0}!", flush=True)
            # Also check pre(s=1) with c0 - 1 or c0 - 2!
            for dc in (-1, -2):
                val1 = 3 * P_hi + ((3 * P_half + c_lin * tb[2] + c0_ + dc) >> 1)
                e_pre1 = int(np.sum(((val1[T5_pre[s_a == 1]] - B3_a[s_a == 1]) >> 3) != q_a[s_a == 1]))
                if e_pre1 < 5:
                    print(f"    with dc={dc} for s=1: err_pre(s=1)={e_pre1}!", flush=True)

print("\n=== [3] Check v[6..1] exact min-AND when w[16] is included! ===", flush=True)
# Remember Theorem A: v7[1..6] is a 100% exact function of (v0, w[16..24])!
# Check v[3..1] unique rows & collisions with w[16..24] vs w[17..24]:
for j, lo_w in ((6, 23), (5, 22), (4, 21), (3, 19), (3, 18), (2, 18), (2, 17), (1, 17), (1, 16)):
    v_lo = v7 & ((1 << j) - 1)
    w_hi = (Y >> lo_w) & ((1 << (25 - lo_w)) - 1)
    key = (w_hi << j) | v_lo
    o = np.argsort(key)
    bad = int(np.sum((key[o][1:] == key[o][:-1]) & (((v7 >> j) & 1)[o][1:] != ((v7 >> j) & 1)[o][:-1])))
    uk = np.unique(key)
    print(f"  v[{j}] from (v[0..{j-1}], w[{lo_w}..24]) [{j+25-lo_w}b]: uniq={len(uk):4d}, bad={bad}", flush=True)
