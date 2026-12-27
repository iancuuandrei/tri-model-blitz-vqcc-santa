#!/usr/bin/env python3
"""
test_m7_decisions.py — Settle the 3 final architecture choices for Q=35, m=7 in <15s:
  1. DIV1 lvl2 (mix12: s1=[0,0,0,0,1,2,3,4], s2=[0,0,0,1,2,3,4,5]) exact Circ test at cap=35!
     Check how many extra Toffolis lvl2 costs in DIV1 vs -45 Tof saved in MAIN (bt=5 lvl0 vs bt=4 lvl1) + -8 Tof in C_rot!
  2. MAIN tail remainder wires (rem_held) for bt=4 (lvl1) and bt=5 (lvl0), AND v7[0] retireability!
  3. f3 unpark AND-count (and exact minimum-bit feature set!) for CX(f3, U[1])!
"""
import os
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

# Hardware H1(m=7, k_lo=7)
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

# Test mix12 FE (s1=[0,0,0,0,1,2,3,4], s2=[0,0,0,1,2,3,4,5])
s1 = [0, 0, 0, 0, 1, 2, 3, 4]
s2 = [0, 0, 0, 1, 2, 3, 4, 5]
_, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
_, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
U = -(v2 + 1) >> 1

f3 = (k >= 8).astype(np.int64)
F_code = np.where(k >= 8, (k & 7) ^ 7, k & 7)
U_p = U ^ (2 * f3)
s_u = (U_p < 0).astype(np.int64)
T_u = np.where(U_p < 0, ~U_p, U_p)
U_tot = U_p + h_hw[s_u, T_u >> 7]

# 1. Check v7[0] retireability from w[16..24] (or w[15..24])!
for bt in (4, 5):
    Y, sigs, fin = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    print(f"\n=== MAIN bt={bt} (mix12 + CX(f3, U[1])) ===", flush=True)
    for lo_w in (16, 15, 14, 13):
        w_hi = (Y >> lo_w) & ((1 << (25 - lo_w)) - 1)
        order = np.argsort(w_hi)
        ks, ts = w_hi[order], (v7 & 1)[order]
        bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
        print(f"  v7[0] from w[{lo_w}..24] ({25-lo_w} bits): bad = {bad}", flush=True)
        if bad == 0:
            break

    # Check ALL cascade v7[j] AND w[20..24] on mix12 + U_p!
    w = [(Y >> j) & 1 for j in range(26)]
    def chk(key, tgt, nm):
        o = np.argsort(key)
        ks, ts = key[o], tgt[o]
        bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
        if bad: print(f"  FAIL {nm}: bad={bad}")
        return bad
    b_all = 0
    b_all += chk((v7 << 1) | w[20], w[21], "w21(v7,w20)")
    b_all += chk((v7 << 1) | w[19], w[20], "w20(v7,w19)")
    for j in (22, 23, 24):
        b_all += chk((v7 << 1) | w[21], w[j], f"w{j}(v7,w21)")
    for j, lo_w in ((6, 22), (5, 21), (4, 20), (3, 19), (2, 18), (1, 17)):
        v_lo = v7 & ((1 << j) - 1)
        w_hi = (Y >> lo_w) & ((1 << (25 - lo_w)) - 1)
        b_all += chk((w_hi << j) | v_lo, (v7 >> j) & 1, f"v[{j}]")
    print(f"  All BM w20..24 + cascade v7[6..1] total bad = {b_all}!", flush=True)

    # Check f3 collisions on F_code >= 5 (4,095 inputs)!
    msk = (F_code >= 5)
    key = (F_code[msk] << 26) | Y[msk]
    o = np.argsort(key)
    bad_f3 = int(np.sum((key[o][1:] == key[o][:-1]) & (f3[msk][o][1:] != f3[msk][o][:-1])))
    print(f"  f3 from (F_code>=5, Y[0..24]): bad = {bad_f3} / {int(msk.sum())}", flush=True)
    # Check smaller subsets of Y for f3 on F_code >= 5!
    # Notice: for x <= 63, w[0..5] might already differ from x >= 64? Wait: why not test small bitmasks!
    for bits_name, mask_fn in [
        ("Y[0..11]", lambda y: y & 0xFFF),
        ("Y[0..14]", lambda y: y & 0x7FFF),
        ("Y[0..7] + v7", lambda y: (y & 0xFF) | (v7[msk] << 8)),
        ("Y[0..10] + Y[18..24]", lambda y: (y & 0x7FF) | (((y >> 18) & 0x7F) << 11)),
    ]:
        ksub = (F_code[msk] << 20) | mask_fn(Y[msk])
        o2 = np.argsort(ksub)
        b2 = int(np.sum((ksub[o2][1:] == ksub[o2][:-1]) & (f3[msk][o2][1:] != f3[msk][o2][:-1])))
        print(f"    f3 from (F_code, {bits_name}): bad = {b2}", flush=True)

# 2. Check exact LP33 AND LP32 (dropping slot 0!) for mix12 + bt=4 and bt=5!
from lp_solver import solve_lp_w26
from explore_m6_model import get_reference
target, tol = get_reference()
for bt in (4, 5):
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp33 = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
    print(f"  LP33 mix12+U_p bt={bt}: margin={lp33['final_margin']:+.3e} ({lp33['worst_ratio']:.4f}x @x={lp33['worst_rat_x']}), C33={lp33['c_rot']:.2f}", flush=True)
