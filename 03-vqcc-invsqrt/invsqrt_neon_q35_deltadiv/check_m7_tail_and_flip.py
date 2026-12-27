#!/usr/bin/env python3
"""
10-second check of:
  1. flip = s21 ^ sig[20] from (v7, R21[0..8]) -> smallest bit subset of R21[0..8] + AND count!
     AND check s23, s22, s21 on 9-bit R_top[8]!
  2. MAIN tail schedules (x2=0 lvl1, x2=1 lvl0/lvl1, x2=2 lvl0) with mix12 & lvl1 FE:
     - exact LP33 AND LP32 (dropping slot 0!) margin
     - exact number of held remainder wires (`rem_held`) at END!
"""
import os
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from lp_solver import solve_lp_w26
import bool_synth as BS

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v7 = Q - 128
delta = n - 16 * d * d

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

# Test both lvl1 and mix12 FE (ZERO f3 parking!)
for fe_nm, s1, s2 in [
    ("lvl1 ", [0,0,0,1,2,3,4,5], [0,0,0,1,2,3,4,5]),
    ("mix12", [0,0,0,0,1,2,3,4], [0,0,0,1,2,3,4,5]),
]:
    _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
    _, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
    U = -(v2 + 1) >> 1
    s_u = (U < 0).astype(np.int64)
    T_u = np.where(U < 0, ~U, U)
    U_tot = U + h_hw[s_u, T_u >> 7]
    print(f"\n=== FE = {fe_nm} (NO f3 parking!) ===", flush=True)
    for bt in (4, 5, 6, 7):
        Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp33 = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
        print(f"  bt={bt}: raw={lp33['raw_worst_ratio']:.3f}x, LP33={lp33['final_margin']:+.3e} "
              f"({lp33['worst_ratio']:.4f}x @x={lp33['worst_rat_x']}), C33={lp33['c_rot']:.2f}", flush=True)

# Check flip = s21 ^ sig[20] on mix12!
_, v1 = nr_div_line(delta, d, 9, [0,0,0,0,1,2,3,4], F_shift=4)
_, v2 = nr_div_line(v1, d, 10, [0,0,0,1,2,3,4,5], F_shift=0)
U = -(v2 + 1) >> 1
s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)
U_tot = U + h_hw[s_u, T_u >> 7]
Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=5)

R_mod = (U_tot >> 13) & 511
R24 = (R_mod - 24 * d) & 511
R23 = (R24 - np.where(sigs[23] == 0, 1, -1) * 4 * d) & 511
R22 = (R23 - np.where(sigs[22] == 0, 1, -1) * 2 * d) & 511
R21 = (R22 - np.where(sigs[21] == 0, 1, -1) * 1 * d) & 511

flip = (sigs[21] ^ sigs[20]).astype(np.uint8)
print("\n=== Check flip = s21 ^ sig[20] from (v7, top bits of R21[0..8]) ===", flush=True)
for nb in range(0, 10):
    top = (R21 >> (9 - nb)) & ((1 << nb) - 1) if nb > 0 else np.zeros_like(R21)
    key = (v7 << nb) | top
    o = np.argsort(key)
    bad = int(np.sum((key[o][1:] == key[o][:-1]) & (flip[o][1:] != flip[o][:-1])))
    print(f"  flip from (v7, R21[{9-nb}..8]) [{7+nb}b]: bad = {bad}", flush=True)
    if bad == 0:
        uk, idx = np.unique(key, return_index=True)
        X_r = np.array([[(kv >> i) & 1 for i in range(7 + nb)] for kv in uk], dtype=np.uint8)
        y_r = flip[idx]
        p = BS.synthesize_fast(X_r, y_r, max_and=12, conf_budget=20000)
        print(f"    -> {len(uk)} uniq rows, synthesized r = {p['r']} ANDs!!", flush=True)
        break

# Also check if s23_aft(v7, R23[8]), s22_aft(v7, R22[8]), s21_bef(v7, R22[8]) are smaller on R[8] than R[9]!
print("\n=== Check s23/s22/s21 on 9-bit R[8] ===", flush=True)
for nm, R_arr, sb in [
    ("s23_bef(v7, R24[8])", R24, sigs[23]),
    ("s23_aft(v7, R23[8])", R23, sigs[23]),
    ("s22_bef(v7, R23[8])", R23, sigs[22]),
    ("s22_aft(v7, R22[8])", R22, sigs[22]),
    ("s21_bef(v7, R22[8])", R22, sigs[21]),
]:
    key = (v7 << 1) | ((R_arr >> 8) & 1)
    o = np.argsort(key)
    bad = int(np.sum((key[o][1:] == key[o][:-1]) & (sb[o][1:] != sb[o][:-1])))
    uk, idx = np.unique(key, return_index=True)
    X_r = np.array([[(kv >> i) & 1 for i in range(8)] for kv in uk], dtype=np.uint8)
    y_r = sb[idx].astype(np.uint8)
    p = BS.synthesize_fast(X_r, y_r, max_and=12, conf_budget=25000)
    print(f"  {nm:24s}: bad={bad}, {len(uk):3d} uniq rows -> r = {p['r']} ANDs!", flush=True)
