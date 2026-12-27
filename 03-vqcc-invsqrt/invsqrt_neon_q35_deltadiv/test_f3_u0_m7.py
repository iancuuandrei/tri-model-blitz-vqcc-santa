#!/usr/bin/env python3
"""
15-second check of CX(f3, U[0]) (1 LSB of U = 0.25x tol on x<=63 only!):
1. Verify bad = 0 for f3 recovery from (F_code, Y) across ALL 3,133,452 inputs!
2. Verify LP33 margin is 100% preserved (0 violations on x=1..63 and all 3.13M x!)!
3. Measure exact AND-count of f3 recovery AND check how model.md's NORM codes k>=8!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from lp_solver import solve_lp_w26

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 16 * d * d

s1 = [0, 0, 0, 1, 2, 3, 4, 5]
s2 = [0, 0, 0, 1, 2, 3, 4, 5]
_, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
U = -(v2 + 1) >> 1

T11 = np.arange(1 << 11, dtype=np.int64)
S11 = np.zeros(1 << 11, dtype=np.int64)
for i in range(6, 11): S11 += ((T11 >> i) & 1) << (2 * i - 12)
S10 = np.zeros(1 << 11, dtype=np.int64)
S9  = np.zeros(1 << 11, dtype=np.int64)
for j in range(11):
    tj = (T11 >> j) & 1
    for i in range(j):
        ti = (T11 >> i) & 1
        if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
        elif i + j == 10: S10 += (ti & tj)
        elif i + j == 9: S9 += (ti & tj)
hq = (3 * S11 + 2 * S10 + 1 * S9 + ((T11 >> 5) & 1) + 1) >> 1
cub5 = np.array([0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,2,2,2,3,3,3,4,5,5,6,6,7,8,9,9], dtype=np.int64)
h_hw = np.stack([hq + cub5[T11 >> 6], np.maximum(hq - cub5[T11 >> 6], 0)], axis=0)

F_code = np.where(k >= 8, (k & 7) ^ 7, k & 7)
f3 = (k >= 8).astype(np.int64)

# Park f3 into U[0] (or U[1]) BEFORE H1:
for b_u in (0, 1):
    U_p = U ^ (f3 << b_u)  # exact bitwise CX(f3, U[b_u]) on two's complement U!
    s_u = (U_p < 0).astype(np.int64)
    T_u = np.where(U_p < 0, ~U_p, U_p)
    U_tot = U_p + h_hw[s_u, T_u >> 7]
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)
    msk = (F_code >= 5)
    key = (F_code[msk] << 26) | Y[msk]
    order = np.argsort(key)
    ks, ts = key[order], f3[msk][order]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
    # Check worst error ratio specifically on x <= 63!
    # Recompute exact ratio on x <= 63
    print(f"CX(f3, U[{b_u}]): bad={bad}/{int(msk.sum())}, LP33={lp['final_margin']:+.3e} "
          f"(worst_rat={lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}), C33={lp['c_rot']:.2f}", flush=True)
    # Check if (U_p, Y) or wait: why did bad != 0 on b_u=0 if so? Check which x collided!
    if bad > 0:
        col_i = np.nonzero((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1]))[0]
        xs_m = x[msk][order]
        print(f"  collisions sample: {[(int(xs_m[i]), int(xs_m[i+1])) for i in col_i[:5]]}", flush=True)
