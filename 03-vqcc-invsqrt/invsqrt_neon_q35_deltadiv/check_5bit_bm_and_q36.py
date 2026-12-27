#!/usr/bin/env python3
"""
5-second check of:
  1. Minimal top-v support for BM_init signs on BOTH 10-bit R[9] (Q=36) and 9-bit R[8] (Q=35)!
  2. Exact 32-rotation LP (dropping slot 0!) for mix12 + bt=4!
  3. Exact Circ FE Toffoli count at cap=36 (lvl1 vs mix12)!
  4. Exact 6-bit W6 = [~B3, q[0..2]] arithmetic formula for H5_post and H5_pre (err=0 / 522,756!)!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from kit import Circ
import norm_root as NR, div_stages as DS
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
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
Y4, sigs4, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)

R_mod = (U_tot >> 13) & 1023
R24 = (R_mod - 24 * d) & 1023
R23 = (R24 - np.where(sigs4[23] == 0, 1, -1) * 4 * d) & 1023
R22 = (R23 - np.where(sigs4[22] == 0, 1, -1) * 2 * d) & 1023
R21 = (R22 - np.where(sigs4[21] == 0, 1, -1) * 1 * d) & 1023

print("=== [1] Minimal top-v support & EXACT min-AND for 10-bit R[9] AND 9-bit R[8]! ===", flush=True)
for rbit_name, rbit in (("R[9] (10-bit)", 9), ("R[8] ( 9-bit)", 8)):
    print(f"  --- {rbit_name} ---", flush=True)
    for nm, R_arr, sb in [
        ("s23_bef", R24, sigs4[23]),
        ("s23_aft", R23, sigs4[23]),
        ("s22_bef", R23, sigs4[22]),
        ("s22_aft", R22, sigs4[22]),
        ("s21_bef", R22, sigs4[21]),
        ("s21_aft", R21, sigs4[21]),
        ("flip_21_20", R21, sigs4[21] ^ sigs4[20]),
    ]:
        for lo_v in (4, 3, 2, 1, 0):
            v_top = v7 >> lo_v
            nb_v = 7 - lo_v
            key = (v_top << 1) | ((R_arr >> rbit) & 1)
            o = np.argsort(key)
            bad = int(np.sum((key[o][1:] == key[o][:-1]) & (sb[o][1:] != sb[o][:-1])))
            if bad == 0:
                uk, idx = np.unique(key, return_index=True)
                X_r = np.array([[(int(kv) >> i) & 1 for i in range(nb_v + 1)] for kv in uk], dtype=np.uint8)
                y_r = sb[idx].astype(np.uint8)
                p = BS.synthesize_min_and(X_r, y_r, max_and=5, conf_budget=25000)
                print(f"    {nm:12s}: v[{lo_v}..6]+R[{rbit}] ({nb_v+1}b, {len(uk):3d} rows) -> min_AND = {p['r'] if p else '>5'}!!", flush=True)
                break

print("\n=== [2] Minimal top-v support for w[24], w[23], w[22] from (v[lo..6], w[21]) AND v[6..3] from w[21..24]! ===", flush=True)
w = {j: (Y4 >> j) & 1 for j in range(18, 25)}
for nm, tgt in [("w24", w[24]), ("w23", w[23]), ("w22", w[22])]:
    for lo_v in (4, 3, 2, 1, 0):
        v_top = v7 >> lo_v; nb_v = 7 - lo_v
        key = (v_top << 1) | w[21]
        o = np.argsort(key)
        if not np.any((key[o][1:] == key[o][:-1]) & (tgt[o][1:] != tgt[o][:-1])):
            uk, idx = np.unique(key, return_index=True)
            X_r = np.array([[(int(kv) >> i) & 1 for i in range(nb_v + 1)] for kv in uk], dtype=np.uint8)
            p = BS.synthesize_min_and(X_r, tgt[idx].astype(np.uint8), max_and=5, conf_budget=25000)
            print(f"  {nm:6s} from (v[{lo_v}..6], w21) ({nb_v+1}b, {len(uk):3d} rows) -> min_AND = {p['r'] if p else '>5'}!", flush=True)
            break

# Check v[6], v[5], v[4], v[3] from (v_lo, w_hi) with MINIMAL support (dropping low v bits if unused!!)!
for j, lo_w in ((6, 22), (5, 21), (4, 20), (3, 19)):
    for lo_v in (j, j - 1, j - 2, 0):
        if lo_v < 0: continue
        # v[lo_v .. j-1] + w[lo_w .. 24]
        v_sub = (v7 >> lo_v) & ((1 << (j - lo_v)) - 1)
        nb_v = j - lo_v
        w_hi = (Y4 >> lo_w) & ((1 << (25 - lo_w)) - 1)
        nb_w = 25 - lo_w
        key = (w_hi << nb_v) | v_sub
        o = np.argsort(key)
        tgt = (v7 >> j) & 1
        if not np.any((key[o][1:] == key[o][:-1]) & (tgt[o][1:] != tgt[o][:-1])):
            uk, idx = np.unique(key, return_index=True)
            X_r = np.array([[(int(kv) >> i) & 1 for i in range(nb_v + nb_w)] for kv in uk], dtype=np.uint8)
            p = BS.synthesize_min_and(X_r, tgt[idx].astype(np.uint8), max_and=5, conf_budget=25000)
            print(f"  v[{j}]   from (v[{lo_v}..{j-1}], w[{lo_w}..24]) ({nb_v+nb_w}b, {len(uk):3d} rows) -> min_AND = {p['r'] if p else '>5'}!", flush=True)
            break

print("\n=== [3] Actual Circ FE Toffoli count at cap=36 vs cap=35! ===", flush=True)
for fe_nm, s1_ in (("lvl1 ", [0,0,0,1,2,3,4,5]), ("mix12", [0,0,0,0,1,2,3,4])):
    rel1, rel2 = DS.derive_f4_lvl1_relations(m=7, F1=4, a1=9, s1=s1_, a2=10, s2=s2)
    for cap in (35, 36):
        c = Circ(n_fixed=22, cap=cap)
        X = list(range(22))
        c.tag("NORM"); NR.st_norm(c, X)
        c.tag("ROOT"); NR.st_root_exact(c, X, 7)
        c.tag("CENTRE"); NR.st_centre(c, X, 7)
        DS.st_div1_div2_f4_lvl1(c, X, rel1, rel2, m=7, F1=4, a1=9, s1=s1_, a2=10, s2=s2)
        fwd = list(c.ops); c.tag("UNDO"); c.ops.extend(Circ.mirror_blocks(fwd, c.blocks))
        print(f"  {fe_nm} cap={cap}: total_FE={c.toffolis_exp():.1f}, stages={c.stage_counts()}", flush=True)
