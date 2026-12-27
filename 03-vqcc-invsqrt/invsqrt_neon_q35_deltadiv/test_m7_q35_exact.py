#!/usr/bin/env python3
"""
15-second exact test of Q = 35, m = 7 delta/d DIV1+DIV2 schedules + improved 1.3-LSB H1(k_lo=8)
+ 33r AND 32r free-offset LP across MAIN bt = 4, 5, 6!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X, MASK64
from lp_solver import solve_lp_w26
from scipy.optimize import linprog

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 7
Q, _ = ref_root(n, m)
d = 2 * Q + 1
v7 = Q - 128
delta = n - 16 * d * d
eps = delta.astype(np.float64) / (16.0 * d.astype(np.float64) ** 2)
u_lin_ex = -0.5 * eps * (2.0 ** 26)

# Improved H1(m=7, k_lo=8, T=10b):
#   Exact 2*h_quad = 3*(T+0.5)^2 / 1024.
#   Keep S9 (exact 3*S9) + S8 (2*S8) + S7 (1*S7) + optimal linear weights on T[0..9]
#   + 5-bit cubic+even table on T[5..9] (32 entries, ONLY 4 bits odd + 1 bit even!)
T10 = np.arange(1 << 10, dtype=np.int64)
t_mid = (T10.astype(np.float64) + 0.5) * 256.0
h_id_0 = 1.5 * t_mid**2 / 2**26 + 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78
h_id_1 = 1.5 * t_mid**2 / 2**26 - 2.5 * t_mid**3 / 2**52 + 4.375 * t_mid**4 / 2**78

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
# Optimal linear half-unit weights on T[0..9]:
lin = np.zeros(1 << 10, dtype=np.int64)
lin_w = []
for i in range(10):
    w_ex = 3.0 * (2.0 ** (i - 10))
    if i < 5: w_ex += 3.0 * (2.0 ** (2 * i - 10))
    for j in range(10):
        if j == i: continue
        if i + j == 8: w_ex += 0.5 * (1.5 - 2.0)
        elif i + j == 7: w_ex += 0.5 * (0.75 - 1.0)
        elif i + j <= 6: w_ex += 0.5 * 3.0 * (2.0 ** (i + j - 10))
    wi = int(np.rint(w_ex))
    lin_w.append(wi)
    if wi != 0: lin += wi * ((T10 >> i) & 1)
hq = (3 * S9 + 2 * S8 + 1 * S7 + lin + 1) >> 1
h_q_ex = 1.5 * t_mid**2 / 2**26
print(f"H1(m=7, k_lo=8): lin_w={lin_w}, hq max err = {np.max(np.abs(hq - h_q_ex)):.3f} LSBs", flush=True)

# 5-bit cubic table on T10[5..9] (32 entries, values 0..10 -> 4 bits!) + 1-bit even offset
k5 = T10 >> 5
cub5 = np.zeros(32, dtype=np.int64)
ev5  = np.zeros(32, dtype=np.int64)
for ki in range(32):
    msk = (k5 == ki)
    r0 = h_id_0[msk] - hq[msk].astype(np.float64)
    r1 = h_id_1[msk] - hq[msk].astype(np.float64)
    best_e, best_eo = 999.0, (0, 0)
    for ev in (0,) if ki == 0 else (-1, 0, 1):
        for od in (0,) if ki == 0 else range(0, 12):
            e = max(float(np.max(np.abs(r0 - (ev + od)))), float(np.max(np.abs(r1 - (ev - od)))))
            if e < best_e:
                best_e, best_eo = e, (ev, od)
    ev5[ki], cub5[ki] = best_eo
h_hw = np.stack([np.maximum(hq + ev5[k5] + cub5[k5], 0), np.maximum(hq + ev5[k5] - cub5[k5], 0)], axis=0)
merr = max(float(np.max(np.abs(h_hw[0] - h_id_0))), float(np.max(np.abs(h_hw[1] - h_id_1))))
print(f"  5-bit cub5={cub5.tolist()}, ev5={ev5.tolist()} -> TOTAL H1 max|h-h_id| = {merr:.3f} LSBs!!", flush=True)

# Also check ideal H1 (to separate FE error from H1 error!)
h_ideal = np.stack([np.rint(h_id_0).astype(np.int64), np.rint(h_id_1).astype(np.int64)], axis=0)

def solve_lp_32r(Y, k_arr, target_u64, tol_u64):
    """Test 32 rotations (dropping slot 0, weight 2^-36 = 2^28, leaving 25 slots + 7 wraps = 32 rot!)"""
    N = len(Y)
    phase = np.zeros(N, dtype=np.uint64)
    fire_slots = np.empty((26, N), dtype=np.uint8)
    for p in range(26):
        j = (p - k_arr) % 26
        bit = ((Y >> j) & 1).astype(np.uint8)
        fire_slots[p] = bit
        if p >= 1:  # DROP slot 0!
            phase += bit.astype(np.uint64) * np.uint64(1 << (p + 28))
    fire_wraps = np.empty((10, N), dtype=np.uint8)
    for p in range(10):
        cond = (k_arr > p).astype(np.uint8)
        bit = (fire_slots[p] & cond).astype(np.uint8)
        fire_wraps[p] = bit
        if p == 0:
            # Wrap 0 without slot 0 has full angle 2^54 (not 2^54 - 2^28)!
            ang = (1 << 54) & MASK64
        elif p < 7:
            ang = ((1 << (p + 54)) - (1 << (p + 28))) & MASK64
        else:
            ang = (1 << (p + 54)) & MASK64
        phase += bit.astype(np.uint64) * np.uint64(ang)
    diff = (phase - target_u64).view(np.int64).astype(np.float64)
    tol_f = tol_u64.astype(np.float64)
    F = np.vstack([fire_slots[1:], fire_wraps[:7], np.ones((1, N), dtype=np.uint8)])  # 25+7+1 = 33 cols (32 rot + offset!)
    M = F.shape[0]
    SCALE = 1e-11
    diff_s, tol_s = diff * SCALE, tol_f * SCALE
    margin_vec = tol_s - np.abs(diff_s)
    active = set(np.argpartition(margin_vec, 300)[:300].tolist()) | set(np.argpartition(-np.abs(diff_s)/tol_s, 150)[:150].tolist()) | set(range(64))
    best_m = -1e30
    for _ in range(16):
        act_arr = np.array(sorted(active), dtype=np.int64)
        Fa = F[:, act_arr].T.astype(np.float64)
        da, ta = diff_s[act_arr], tol_s[act_arr]
        K = len(act_arr)
        c_obj = np.zeros(M + 1); c_obj[M] = -1.0
        A_ub = np.empty((2*K, M+1)); A_ub[:K,:M]=Fa; A_ub[:K,M]=1.0; A_ub[K:,:M]=-Fa; A_ub[K:,M]=1.0
        b_ub = np.empty(2*K); b_ub[:K]=ta-da; b_ub[K:]=ta+da
        res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub, bounds=[(-1e5,1e5)]*M+[(-1e6,1e6)], method="highs")
        if not res.success: break
        d_int = np.round(res.x[:M] / SCALE).astype(np.int64)
        new_err = diff + (F.T.astype(np.float64) @ d_int.astype(np.float64))
        margins = tol_f - np.abs(new_err)
        min_m = float(np.min(margins))
        if min_m > best_m: best_m = min_m
        if min_m >= res.x[M]/SCALE - 1e4: break
        added = 0
        for wi in np.argpartition(margins, 120)[:120].tolist():
            if wi not in active: active.add(wi); added += 1
        if not added: break
    if best_m > 0:
        t_per = 0.56 * np.log2(32 * float(1 << 64) / (np.pi * best_m)) + 5.3
        c_rot = (32 * t_per + 4) / 4.0
    else:
        c_rot = float("inf")
    return best_m, c_rot

# Test exact m=7 delta/d DIV1+DIV2 configs (ALL producing exact 19-bit U, WITH f3 parked in R2[0]!):
#   Config 1: F1=4, a1=9,  L1=8 (x2+lvl1: [0,0,0,0,1,2,3,4]) + DIV2 F2=0, a2=10, L2=8 (x2+lvl1: [0,0,0,0,1,2,3,4])
#   Config 2: F1=5, a1=10, L1=7 (lvl1: [0,0,0,1,2,3,4])      + DIV2 F2=1, a2=11, L2=7 (lvl1: [0,0,0,1,2,3,4]) [wait: 5+1+7+7=20 -> 19-bit U!!]
#   Config 3: F1=4, a1=9,  L1=8 (lvl1: [0,0,0,1,2,3,4,5])    + DIV2 F2=1, a2=11, L2=7 (lvl1: [0,0,0,1,2,3,4]) [wait: 4+1+8+7=20 -> 19-bit U!!]
#   Config 4: F1=5, a1=10, L1=7 (lvl0: [0,0,1,2,3,4,5])      + DIV2 F2=1, a2=11, L2=7 (lvl0: [0,0,1,2,3,4,5]) [ZERO lvl1 wire!!]
configs = [
    ("C1: F4/F0 L8/L8 x2+lvl1", 4, 9,  [0,0,0,0,1,2,3,4], 0, 10, [0,0,0,0,1,2,3,4]),
    ("C2: F5/F1 L7/L7 lvl1   ", 5, 10, [0,0,0,1,2,3,4],   1, 11, [0,0,0,1,2,3,4]),
    ("C3: F4/F1 L8/L7 lvl1   ", 4, 9,  [0,0,0,1,2,3,4,5], 1, 11, [0,0,0,1,2,3,4]),
    ("C4: F5/F1 L7/L7 lvl0   ", 5, 10, [0,0,1,2,3,4,5],   1, 11, [0,0,1,2,3,4,5]),
]

for nm, F1, a1, s1, F2, a2, s2 in configs:
    _, v1 = nr_div_line(delta, d, a1, s1, F_shift=F1)
    v1_p = v1 - (k >= 8).astype(np.int64)
    _, v2 = nr_div_line(v1_p, d, a2, s2, F_shift=F2)
    U = -(v2 + 1) >> 1
    eU = np.abs(U.astype(np.float64) - u_lin_ex)
    s_u = (U < 0).astype(np.int64)
    T_u = np.where(U < 0, ~U, U)
    print(f"\n================ {nm}: max |U - u_lin| = {eU.max():.3f} LSBs ({eU.max()/4:.3f}x tol), U=[{U.min()},{U.max()}] ================", flush=True)
    for hnm, htbl in (("hw_H1 ", h_hw), ("id_H1 ", h_ideal)):
        mx = int((U + htbl[s_u, T_u >> 8]).max())
        sh = min(0, (1 << 18) - 1 - mx)
        U_tot = U + np.maximum(htbl[s_u, T_u >> 8] + sh, 0)
        for bt in (4, 5, 6):
            Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
            lp33 = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=True)
            s32 = ""
            if lp33['final_margin'] > 4e7:
                m32, c32 = solve_lp_32r(Y, k, target, tol)
                s32 = f" | 32r: m={m32:+.2e} C={c32:.2f}"
            print(f"  {hnm} bt={bt} (sh={sh}): raw={lp33['raw_worst_ratio']:.3f}x, LP33={lp33['final_margin']:+.3e}, C33={lp33['c_rot']:.2f}{s32}", flush=True)
