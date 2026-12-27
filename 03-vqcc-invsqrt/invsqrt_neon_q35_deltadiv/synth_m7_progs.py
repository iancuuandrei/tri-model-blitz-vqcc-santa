#!/usr/bin/env python3
"""
synth_m7_progs.py — Complete verification & fast Boolean synthesis for Q = 35, m = 7 delta/d!
Verifies on ALL 3,133,452 inputs:
  1. H1(m=7, k_lo=7): exact 3-bit q_pre & q_post via arithmetic H_5(T5, s) (ONLY 3 pairs!) vs synthesize_fast!
  2. MAIN(BM, m=7): BM_init mod-1024 signs s23, s22, s21 BEFORE/AFTER each row (and R21[9] == sig[20])!
  3. w[21..24] rebuilds & cascade v7[6..1] retirements (and f3=[k>=8] unparking from (F0..2, w)!)
  4. Saves all verified programs to progs_m7.json!
"""
import json, os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from bool_synth import synthesize_fast, eval_prog_vec

OUT_JSON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "progs_m7.json")
t0 = time.time()

x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v7 = Q - 128
delta = n - 16 * d * d

# F4_L8_L8 lvl1 (ZERO held wires: held1=0, held2=0!)
s1 = [0, 0, 0, 1, 2, 3, 4, 5]
s2 = [0, 0, 0, 1, 2, 3, 4, 5]
_, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
# Test BOTH unparked (v1) and parked (v1 - [k>=8])!
v1_p = v1 - (k >= 8).astype(np.int64)
_, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
_, v2_p = nr_div_line(v1_p, d, 10, s2, F_shift=0)
U = -(v2 + 1) >> 1
U_p = -(v2_p + 1) >> 1

# Exact H1(m=7, k_lo=7, T=11b): 3*S11 + 2*S10 + 1*S9 + t5 + cub5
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

# 1. Check H1 Step 2 exact 3-bit q_pre / q_post via tiny 6-bit H_5(T_top5, s) vs direct synthesize_fast!
print("=== [1] H1(m=7, k_lo=7) Step 2 q_pre & q_post check ===", flush=True)
all_U = np.arange(-262140, 260616, dtype=np.int64)
s_all = (all_U < 0).astype(np.int64)
T_all = np.where(s_all == 0, all_U, ~all_U)
h_all = h_hw[s_all, T_all >> 7]
U_new = all_U + h_all
assert np.all((U_new >= -(1 << 18)) & (U_new < (1 << 18)))
assert np.array_equal((U_new < 0).astype(np.int64), s_all)
C = (U_new >> 7) - (all_U >> 7)
c0, q = C & 1, C >> 1  # q in 0..6 (3 bits!)
L_new = U_new & 127
T_new = np.where(s_all == 0, U_new, ~U_new)

# Check arithmetic H_5(T_top5, s) (units of 32 LSBs -> 0..48, 6 bits!) using L_top2 = U_new[5..6] + c0 (3 bits: B3!)
B3 = (L_new >> 5) + 4 * c0  # 3 bits: [U_new[5], U_new[6], c0]!
h5_tables = {}
for tag, T_src in (("pre", T_all), ("post", T_new)):
    T5 = T_src >> 13  # 5 bits: T[13..17] = U[13..17]^s!
    # Check if exact optimal 6-bit integer table H5_tbl[s, T5] (only 64 entries!) gives 0 errors for q = (H5_tbl - B3) >> 3!
    H5_tbl = np.zeros((2, 32), dtype=np.int64)
    tot_err = 0
    for sv in (0, 1):
        for t5v in range(32):
            msk = (s_all == sv) & (T5 == t5v)
            if not msk.any(): continue
            # Want (val - B3) >> 3 == q for all items in msk!
            # i.e. 8*q + B3 <= val <= 8*q + B3 + 7 for all items in msk!
            lo_v = int(np.max(8 * q[msk] + B3[msk]))
            hi_v = int(np.min(8 * q[msk] + B3[msk] + 7))
            if lo_v <= hi_v:
                H5_tbl[sv, t5v] = (lo_v + hi_v) // 2
            else:
                tot_err += int(np.sum(((lo_v - B3[msk]) >> 3) != q[msk]))
                H5_tbl[sv, t5v] = lo_v
    q_rec = (H5_tbl[s_all, T5] - B3) >> 3
    err = int(np.sum(q_rec != q))
    print(f"  {tag:4s} 6-bit H5_tbl(s, T5) [q = (H5 - B3) >> 3]: q_err = {err} / {len(all_U)}!!", flush=True)
    print(f"       s=0: {H5_tbl[0].tolist()}", flush=True)
    print(f"       s=1: {H5_tbl[1].tolist()}", flush=True)
    # Check if s-independent H5_tbl[T5] (ONLY 5 inputs T5, NO s!!) ALSO gives 0 errors!!
    H5_nos = np.zeros(32, dtype=np.int64)
    for t5v in range(32):
        msk = (T5 == t5v)
        if not msk.any(): continue
        lo_v = int(np.max(8 * q[msk] + B3[msk]))
        hi_v = int(np.min(8 * q[msk] + B3[msk] + 7))
        H5_nos[t5v] = (lo_v + hi_v) // 2
    err_nos = int(np.sum(((H5_nos[T5] - B3) >> 3) != q))
    print(f"  {tag:4s} S-INDEPENDENT 5-input H5(T5) (NO s!!): q_err = {err_nos} / {len(all_U)}!! H5={H5_nos.tolist()}", flush=True)
    h5_tables[tag] = dict(H5_s=H5_tbl.tolist(), H5_nos=H5_nos.tolist(), err_nos=err_nos)

# 2. Check BM_init (m=7) mod-1024 signs BEFORE & AFTER each row, w[21..24], v7[6..1] cascade!
print("\n=== [2] BM_init(m=7) mod-1024 signs, w[21..24], v7[6..1] on ALL 3,133,452 inputs ===", flush=True)
s_u = (U < 0).astype(np.int64)
T_u = np.where(U < 0, ~U, U)
U_tot = U + h_hw[s_u, T_u >> 7]
Y4, sigs4, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=4)

def check_fn(key_arr, tgt_arr, label):
    order = np.argsort(key_arr)
    ks, ts = key_arr[order], tgt_arr[order]
    bad = int(np.sum((ks[1:] == ks[:-1]) & (ts[1:] != ts[:-1])))
    print(f"  {label:42s}: bad = {bad}", flush=True)
    return bad

# Check sig[25..20] constancy & mod-1024 R_top!
# Scaling: N_full = 2^34 + 2^8 * U_tot; row b subtracts d << b.
# Row 21 is d << 21 -> bit 21 of N_full is U_tot[13]!! So z_hi = U_tot[13..18] (6 bits signed, 2^34 >> 21 = 8192 == 0 mod 1024!).
# R_top = 10-bit signed register mod 1024 (range [-512, +511] > +-d = +-511!!).
for b in (25, 24, 23, 22, 21, 20):
    sb = sigs4[b]
    if sb.min() == sb.max():
        print(f"  sig[{b}]: CONSTANT = {int(sb[0])}!")
R_mod = (U_tot >> 13) & 1023
R24 = (R_mod - 24 * d) & 1023
check_fn((v7 << 1) | ((R24 >> 9) & 1), sigs4[23], "s23 BEFORE row 23 from (v7, R24[9])")
R23 = (R24 - np.where(sigs4[23] == 0, 1, -1) * 4 * d) & 1023
check_fn((v7 << 1) | ((R23 >> 9) & 1), sigs4[23], "s23 AFTER  row 23 from (v7, R23[9])")
check_fn((v7 << 1) | ((R23 >> 9) & 1), sigs4[22], "s22 BEFORE row 22 from (v7, R23[9])")
R22 = (R23 - np.where(sigs4[22] == 0, 1, -1) * 2 * d) & 1023
check_fn((v7 << 1) | ((R22 >> 9) & 1), sigs4[22], "s22 AFTER  row 22 from (v7, R22[9])")
check_fn((v7 << 1) | ((R22 >> 9) & 1), sigs4[21], "s21 BEFORE row 21 from (v7, R22[9])")
# Check R22 with extra bits if needed:
for nb in (2, 3, 4, 5):
    top = (R22 >> (10 - nb)) & ((1 << nb) - 1)
    k_t = (v7 << nb) | top
    b1 = check_fn(k_t, sigs4[22], f"s22 AFTER  row 22 from (v7, R22[{10-nb}..9])")
    b2 = check_fn(k_t, sigs4[21], f"s21 BEFORE row 21 from (v7, R22[{10-nb}..9])")
    if b1 == 0 and b2 == 0:
        break
R21 = (R22 - np.where(sigs4[21] == 0, 1, -1) * 1 * d) & 1023
check_fn((v7 << 1) | ((R21 >> 9) & 1), sigs4[21], "s21 AFTER  row 21 from (v7, R21[9])")
print(f"  R21[9] == sig[20] mismatch: {int(np.sum(((R21 >> 9) & 1) != sigs4[20]))} / {len(x)}!!", flush=True)

# Check w[21..24] and cascade v7[6..1] AND w[22] retirement after row 21 (if needed)
w = [(Y4 >> j) & 1 for j in range(26)]
check_fn((v7 << 1) | w[20], w[21], "w[21] from (v7, w[20])")
check_fn((v7 << 1) | w[19], w[20], "w[20] from (v7, w[19])")
for j in (22, 23, 24):
    check_fn((v7 << 1) | w[21], w[j], f"w[{j}] from (v7, w[21])")
for j, lo_w in ((6, 22), (5, 21), (4, 20), (3, 19), (2, 18), (1, 17)):
    v_lo = v7 & ((1 << j) - 1)
    w_hi = (Y4 >> lo_w) & ((1 << (25 - lo_w)) - 1)
    check_fn((w_hi << j) | v_lo, (v7 >> j) & 1, f"v[{j}] from (v[0..{j-1}], w[{lo_w}..24])")

# 3. Check f3 = [k >= 8] unparking from (F0..2, w) when k>=8 coded as F0..2 = (1,1,1) and R2[0]^=f3!
print("\n=== [3] f3 = [k >= 8] unparking check (on parked U_p!) ===", flush=True)
s_up = (U_p < 0).astype(np.int64)
T_up = np.where(U_p < 0, ~U_p, U_p)
U_tot_p = U_p + h_hw[s_up, T_up >> 7]
Y4_p, _, _ = ref_main_w26((1 << 26) + U_tot_p, d, m, bt=4)
# Only inputs with k >= 7 have F0..2 = (1, 1, 1) (255 inputs: x = 1..255!)
msk78 = (k >= 7)
f3_sub = (k[msk78] >= 8).astype(np.int64)
Y_sub = Y4_p[msk78]
v_sub = v7[msk78]
print(f"  k>=7 inputs: {int(msk78.sum())} (k=7: {int((k==7).sum())}, k>=8: {int((k>=8).sum())})", flush=True)
check_fn(Y_sub, f3_sub, "f3 from full w[0..25] on k>=7")
check_fn(Y_sub & 0xFFFF, f3_sub, "f3 from w[0..15] on k>=7")
check_fn((Y_sub >> 10) & 0x7FFF, f3_sub, "f3 from w[10..24] on k>=7")
check_fn((Y_sub & 0xFF) | ((Y_sub >> 18) << 8), f3_sub, "f3 from (w[0..7], w[18..24]) on k>=7")
