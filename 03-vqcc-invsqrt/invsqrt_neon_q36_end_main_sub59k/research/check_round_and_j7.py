# SPDX-License-Identifier: Apache-2.0
"""Check FULL 3,133,452 margin of:
1. exact_round = ((a<<7) + d//2) // d (with observable AND with nowrap) for R=33 and R=32!
2. BM_TAIL j=6, j=7 linear carries using ALL available wires (s_1..s_j, v_0..v_6) for FREE margin boost!
3. BM_TAIL j=5, j=4 using s_3, s_4 (0 extra T!) for FREE margin boost!
"""
import numpy as np, math
from pathlib import Path
from scipy.optimize import linprog
from router import observable

z = np.load(Path(__file__).resolve().parent / 'full_domain_cache.npz')
x = z['x']; k = z['k']; q = z['q']; d = z['d']
t_ref = z['t_ref']; tol = z['tol']; off_ang = z['off_ang']
v0 = z['v0']; y0 = z['y0']
tol_f = tol.astype(np.float64)

# Reconstruct a_num = (1<<27) + u from y0, v0, d:
# y0 = 2*h + (v0>=0), v0 = a - (2*h+1)*d => a = (y0 - (v0>=0) + 1)*d + v0
a_num = (y0 - (v0 >= 0).astype(np.int64) + 1) * d + v0

def full_lp(w, cols_idx, label, free_bias=True):
    R = len(cols_idx)
    err = ((w.astype(np.uint64) << np.uint64(28)) + off_ang - t_ref).view(np.int64).astype(np.float64)
    for j_drop in set(range(33)) - set(cols_idx):
        err -= (((w >> j_drop) & 1).astype(np.float64)) * float(1 << (28 + j_drop))
    act = np.unique(np.r_[np.arange(0, 2048), np.linspace(0, len(x) - 1, 800, dtype=int)])
    cols_arr = np.array(cols_idx, dtype=np.int64)
    for it in range(22):
        Aa = ((w[act, None] >> cols_arr) & 1).astype(np.float64)
        if free_bias: Aa = np.column_stack([Aa, np.ones(len(act), dtype=np.float64)])
        ea = err[act]; ta = tol_f[act]; ncols = Aa.shape[1]
        c_obj = np.zeros(ncols + 1); c_obj[-1] = -1.0
        Aub = np.vstack([np.column_stack([Aa, np.ones(len(act))]), np.column_stack([-Aa, np.ones(len(act))])])
        bub = np.concatenate([ta - ea, ta + ea])
        res = linprog(c_obj, A_ub=Aub, b_ub=bub, bounds=[(None, None)] * (ncols + 1), method='highs')
        sol = res.x[:ncols]; mv = res.x[-1]
        d_vec = np.zeros(33, dtype=np.float64)
        for ci, col in enumerate(cols_idx): d_vec[col] = sol[ci]
        bias = sol[-1] if free_bias else 0.0
        t0_l = np.zeros(2048); t1_l = np.zeros(2048); t2_l = np.zeros(2048)
        for b in range(11):
            t0_l += ((np.arange(2048) >> b) & 1) * d_vec[b]
            t1_l += ((np.arange(2048) >> b) & 1) * d_vec[11 + b]
            t2_l += ((np.arange(2048) >> b) & 1) * d_vec[22 + b]
        pred = err + bias + t0_l[w & 2047] + t1_l[(w >> 11) & 2047] + t2_l[(w >> 22) & 2047]
        sl = tol_f - np.abs(pred)
        mn = float(sl.min()); wi = int(np.argmin(sl))
        if mn >= mv - 20.0:
            chg = R / 4.0 * (0.56 * math.log2(2**64 * R / (math.pi * mn)) + 5.3) if mn > 0 else float('inf')
            print(f'  {label:36s}: margin={mn:>14.1f}  chg={chg:8.4f}  (worst x={int(x[wi])}, k={int(k[wi])})', flush=True)
            return mn, chg
        viol = np.flatnonzero(sl < mv - 1.0)
        pick = viol[np.argpartition(sl[viol], 80)[:80]] if len(viol) > 80 else viol
        act = np.unique(np.r_[act, pick])
    return mn, float('inf')

print('=== 1. Check exact_floor vs exact_round (FULL 3.13M!) ===')
y_floor = (a_num << 7) // d
y_round = ((a_num << 7) + (d >> 1)) // d
# Verify y_floor matches K=7:
# Note: in #44, y has range [2^25, 2^26)! Check y_floor range:
print(f'y_floor range: [{int(y_floor.min())}, {int(y_floor.max())}], y0<<7 range: [{int((y0<<7).min())}, {int((y0<<7).max())}]')
# Check y_round bit 25: does y_round ever reach 2^26?
print(f'y_round >= 2^26 count: {int(np.sum(y_round >= (1<<26)))}')
y_round_c = np.minimum(y_round, (1 << 26) - 1)
full_lp(observable(y_round_c, k), list(range(33)), 'exact_round obs R=33 (bias=0)', free_bias=False)
full_lp(observable(y_round_c, k), list(range(1, 33)), 'exact_round obs R=32 (free bias)', free_bias=True)
full_lp(y_round_c << k, list(range(1, 33)), 'exact_round nowrap R=32 (free bias)', free_bias=True)
full_lp(y_floor << k, list(range(1, 33)), 'exact_floor nowrap R=32 (free bias)', free_bias=True)

print('\n=== 2. Check #44 BM_TAIL with j=7 carry = v5/v6/s6/s7 (0 extra T!) ===')
# Run #44 BM_TAIL up to j=6, then test different j=7 carries and j=6 carries!
v = v0.copy(); y = y0.copy(); ref = np.zeros_like(v)
ss = {}
for j in range(1, 7):
    s = (v < 0).astype(np.int64); ss[j] = s
    hi = (d >> (j - 1)) & 1; low_b = (d >> max(0, j - 2)) & 1
    if j == 2: ref = s.copy()
    if j == 1: c = s
    elif j == 2: c = 1 - s
    elif j < 5: c = np.where(s == ref, low_b, hi)
    elif j == 5: c = hi | (s ^ ref ^ low_b)
    else: c = hi
    val = v - (1 - 2 * s) * ((d >> j) + c)
    b = 1 << (10 - j - 1)
    v = ((val + b) & (2 * b - 1)) - b
    y = y * 2 + (v >= 0).astype(np.int64)

s7 = (v < 0).astype(np.int64)
for nm, c7 in [
    ('#44 base (v6)', (d >> 7) & 1),
    ('v5', (d >> 6) & 1),
    ('v6^s7', ((d >> 7) & 1) ^ s7),
    ('v6^s6', ((d >> 7) & 1) ^ ss[6]),
    ('v6^s7^s6', ((d >> 7) & 1) ^ s7 ^ ss[6]),
    ('v6^s7^ref', ((d >> 7) & 1) ^ s7 ^ ref),
    ('v5^s7^ss6', ((d >> 6) & 1) ^ s7 ^ ss[6]),
    ('1^v6', 1 ^ ((d >> 7) & 1)),
    ('s7', s7),
    ('1^s7', 1 ^ s7),
]:
    val = v - (1 - 2 * s7) * (((d >> 8) + c7) << 1)
    v7 = ((val + 2) & 3) - 2
    y_cand = y * 2 + (v7 >= 0).astype(np.int64)
    full_lp(observable(y_cand, k), list(range(33)), f'j7 c={nm:10s} R=33', free_bias=False)
