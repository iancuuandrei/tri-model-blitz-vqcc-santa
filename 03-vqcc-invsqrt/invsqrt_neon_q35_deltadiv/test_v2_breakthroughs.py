#!/usr/bin/env python3
"""
15-second test of the TWO V2 breakthroughs:
  1. H1(m=7, k_lo=8, T=10b, ONLY 2-bit q in 0..3!) on mix12 FE (bt=4 & bt=5) across ALL 3,133,452 inputs!
     Also check exact 2-bit q_pre / q_post tables (only 16..32 entries!!)!
  2. Check exact minimal-support AND/ESOP counts for v[6..1] (with extra live w[15..17]!)
     and BM_init (s23, s22, s21, flip_21_20, ret_sig20, ret_sig19) & w24..w20!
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

# === [1] H1(m=7, k_lo=8, T=10b, 2-bit q in 0..3!) on mix12 FE ===
T10 = np.arange(1 << 10, dtype=np.int64)
t_mid = (T10.astype(np.float64) + 0.5) * 256.0
S9 = np.zeros(1 << 10, dtype=np.int64)
for i in range(5, 10): S9 += ((T10 >> i) & 1) << (2 * i - 10)
S8 = np.zeros(1 << 10, dtype=np.int64)
S7 = np.zeros(1 << 10, dtype=np.int64)
for j in range(10):
    tj = (T10 >> j) & 1
    for i in range(j):
        ti = (T10 >> i) & 1
        if i + j >= 9: S9 += (ti & tj) << (i + j - 9)
        elif i + j == 8: S8 += (ti & tj)
        elif i + j == 7: S7 += (ti & tj)
hq8 = (3 * S9 + 2 * S8 + 1 * S7 + ((T10 >> 4) & 1) + 1) >> 1
k4 = T10 >> 6
cub4 = np.array([int(np.rint(0.5 * ((2.5 * t_mid[k4 == ki]**3 / 2**52).min() + (2.5 * t_mid[k4 == ki]**3 / 2**52).max()))) for ki in range(16)], dtype=np.int64)
h_hw8 = np.stack([hq8 + cub4[k4], np.maximum(hq8 - cub4[k4], 0)], axis=0)
print(f"=== [1] H1(m=7, k_lo=8, T=10b, 2-bit q!): cub4={cub4.tolist()} ===", flush=True)

for fe_nm, s1, s2 in [
    ("mix12", [0,0,0,0,1,2,3,4], [0,0,0,1,2,3,4,5]),
    ("lvl2 ", [0,0,0,0,1,2,3,4], [0,0,0,0,1,2,3,4]),
]:
    _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
    _, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
    U = -(v2 + 1) >> 1
    su = (U < 0).astype(np.int64)
    Tu = np.where(U < 0, ~U, U)
    U_tot = U + h_hw8[su, Tu >> 8]
    for bt in (4, 5):
        Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
        lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=False)
        print(f"  {fe_nm} k_lo=8 bt={bt}: raw={lp['raw_worst_ratio']:.3f}x, LP33={lp['final_margin']:+.3e} "
              f"({lp['worst_ratio']:.5f}x @x={lp['worst_rat_x']}), C33={lp['c_rot']:.3f}", flush=True)

# Check exact 2-bit q_pre & q_post for k_lo=8 on ALL 522,756 U!
all_U = np.arange(-262140, 260616, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
U_new = all_U + h_hw8[s_all, T_all >> 8]
C = (U_new >> 8) - (all_U >> 8)
c0, q = C & 1, C >> 1  # q in 0..3 (ONLY 2 BITS!)
T_new = np.where(s_all == 0, U_new, ~U_new)
L_new = U_new & 255
print(f"\n  k_lo=8 Step 2: C in [{C.min()},{C.max()}], q in [{q.min()},{q.max()}] (2 BITS!)", flush=True)
for tag, T_src in (("pre ", T_all), ("post", T_new)):
    # Check minimal (s?, T_top, L_top, c0) for q[0] and q[1]!
    for use_s in (False, True):
        for bt_top in (4, 5):
            for bl_top in (1, 2):
                tt = T_src >> (18 - bt_top)
                lt = L_new >> (8 - bl_top)
                key = (((tt << bl_top) | lt) << 1) | c0
                if use_s: key = (key << 1) | s_all
                n_in = bt_top + bl_top + 1 + (1 if use_s else 0)
                o = np.argsort(key)
                bad = int(np.sum((key[o][1:] == key[o][:-1]) & (q[o][1:] != q[o][:-1])))
                if bad == 0:
                    uk, idx = np.unique(key, return_index=True)
                    X_r = np.array([[(int(kv) >> i) & 1 for i in range(n_in)] for kv in uk], dtype=np.uint8)
                    p0 = BS.synthesize_min_and(X_r, (q[idx] & 1).astype(np.uint8), max_and=5, conf_budget=25000)
                    p1 = BS.synthesize_min_and(X_r, ((q[idx] >> 1) & 1).astype(np.uint8), max_and=5, conf_budget=25000)
                    print(f"    {tag} use_s={use_s} (T{bt_top}, L{bl_top}, c0) [{n_in}b, {len(uk)} rows]: "
                          f"q0_r={p0['r'] if p0 else '>5'}, q1_r={p1['r'] if p1 else '>5'}!!", flush=True)
                    break
            else:
                continue
            break

# === [2] Check v[1], v[2], v[3] using EXTRA ALREADY-LIVE w bits (and direct d_est = 2^34 / Y_hi!) ===
print("\n=== [2] Check v[1..3] complexity vs support width ===", flush=True)
_, v1 = nr_div_line(delta, d, 9, [0,0,0,0,1,2,3,4], F_shift=4)
_, v2 = nr_div_line(v1, d, 10, [0,0,0,1,2,3,4,5], F_shift=0)
U = -(v2 + 1) >> 1
su = (U < 0).astype(np.int64); Tu = np.where(U < 0, ~U, U)
U_tot = U + h_hw8[su, Tu >> 8]
Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=5)

# Check v_est = ((1 << 17) // (Y >> 17) - 257) >> 1 vs true v7!
Y_hi10 = (Y >> 16)  # 10 bits: [512..1023]
d_est = ((1 << 18) + (Y_hi10 >> 1)) // Y_hi10
v_est = (d_est - 257) >> 1
dv = v7 - v_est
print(f"  v7 - v_est(Y[16..25]): range=[{dv.min()}, {dv.max()}], exact={100*np.mean(dv==0):.1f}%, |dv|<=1: {100*np.mean(np.abs(dv)<=1):.2f}%!", flush=True)
# Check how well v[j] is predicted by (w[lo..24], v[0..j-1]) or even just w[lo..24]!
for j in (4, 3, 2, 1):
    for lo_w in (21 - (4 - j), 20 - (4 - j), 19 - (4 - j), 18 - (4 - j)):
        if lo_w < 14: continue
        w_hi = (Y >> lo_w) & ((1 << (25 - lo_w)) - 1)
        # Without v_lo at all?
        o0 = np.argsort(w_hi)
        bad0 = int(np.sum((w_hi[o0][1:] == w_hi[o0][:-1]) & (((v7 >> j) & 1)[o0][1:] != ((v7 >> j) & 1)[o0][:-1])))
        # With ONLY v[j-1] (1 bit!)?
        k1 = (w_hi << 1) | ((v7 >> (j - 1)) & 1)
        o1 = np.argsort(k1)
        bad1 = int(np.sum((k1[o1][1:] == k1[o1][:-1]) & (((v7 >> j) & 1)[o1][1:] != ((v7 >> j) & 1)[o1][:-1])))
        print(f"  v[{j}] from w[{lo_w}..24] ({25-lo_w}b): bad_no_v={bad0:4d}, bad_with_v[{j-1}]={bad1:4d}", flush=True)
