# SPDX-License-Identifier: Apache-2.0
"""Scan 0-Toffoli margin boosters on FULL 3,133,452 domain:
1. Free CX(a/b/l/h, lane[0]) on r=0,1,2,3 (j=0,1,2,3) in router.py (0.00 T!)
2. Free BM_TAIL carries using previous signs s_{j-1} on j=3,4,5,6,7 (0.00 T!)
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

def full_lp(w, label, free_bias=False):
    R = 33
    err = ((w.astype(np.uint64) << np.uint64(28)) + off_ang - t_ref).view(np.int64).astype(np.float64)
    act = np.unique(np.r_[np.arange(0, 2048), np.linspace(0, len(x) - 1, 800, dtype=int)])
    cols_arr = np.arange(33, dtype=np.int64)
    for it in range(22):
        Aa = ((w[act, None] >> cols_arr) & 1).astype(np.float64)
        if free_bias: Aa = np.column_stack([Aa, np.ones(len(act), dtype=np.float64)])
        ea = err[act]; ta = tol_f[act]; ncols = Aa.shape[1]
        c_obj = np.zeros(ncols + 1); c_obj[-1] = -1.0
        Aub = np.vstack([np.column_stack([Aa, np.ones(len(act))]), np.column_stack([-Aa, np.ones(len(act))])])
        bub = np.concatenate([ta - ea, ta + ea])
        res = linprog(c_obj, A_ub=Aub, b_ub=bub, bounds=[(None, None)] * (ncols + 1), method='highs')
        sol = res.x[:ncols]; mv = res.x[-1]
        if mv < 65e6:
            return mv, float('inf')
        t0_l = np.zeros(2048); t1_l = np.zeros(2048); t2_l = np.zeros(2048)
        for b in range(11):
            t0_l += ((np.arange(2048) >> b) & 1) * sol[b]
            t1_l += ((np.arange(2048) >> b) & 1) * sol[11 + b]
            t2_l += ((np.arange(2048) >> b) & 1) * sol[22 + b]
        bias = sol[-1] if free_bias else 0.0
        pred = err + bias + t0_l[w & 2047] + t1_l[(w >> 11) & 2047] + t2_l[(w >> 22) & 2047]
        sl = tol_f - np.abs(pred)
        mn = float(sl.min()); wi = int(np.argmin(sl))
        if mn >= mv - 20.0:
            chg = R / 4.0 * (0.56 * math.log2(2**64 * R / (math.pi * mn)) + 5.3)
            print(f'  {label:34s}: margin={mn:>12.1f}  chg={chg:8.4f} (delta={chg-234.4914:+.4f} T-eq) worst x={int(x[wi])}', flush=True)
            return mn, chg
        viol = np.flatnonzero(sl < mv - 1.0)
        pick = viol[np.argpartition(sl[viol], 80)[:80]] if len(viol) > 80 else viol
        act = np.unique(np.r_[act, pick])
    return mn, float('inf')

# Compute #44 baseline y and intermediate signs ss[1..7]:
v = v0.copy(); y = y0.copy(); ref = np.zeros_like(v)
ss = {}; vs_hist = {}
for j in range(1, 8):
    vs_hist[j] = v.copy()
    s = (v < 0).astype(np.int64); ss[j] = s
    hi = (d >> (j - 1)) & 1; low_b = (d >> max(0, j - 2)) & 1
    if j == 2: ref = s.copy()
    if j == 1: c = s
    elif j == 2: c = 1 - s
    elif j < 5: c = np.where(s == ref, low_b, hi)
    elif j == 5: c = hi | (s ^ ref ^ low_b)
    elif j == 6: c = hi
    else: c = (d >> 7) & 1
    pos = 1 if j == 7 else 0
    val = v - (1 - 2 * s) * (((d >> (j + pos)) + c) << pos)
    b = 1 << (10 - j - 1)
    v = ((val + b) & (2 * b - 1)) - b
    y = y * 2 + (v >= 0).astype(np.int64)

w_base = observable(y, k)
print('=== 0. Sanity baseline ===')
full_lp(w_base, '#44 baseline')

# 1. Check FREE CX(a/b/l/h, lane[0]) on j=0,1,2,3 (Wait: ONLY on k where bit j is a wrap bit, i.e., if we flip j=0 when k=0, that corrupts y[0]!
# Wait: for k=0, a=b=l=h=0! For k=1, a=1,b=0,l=0,h=0! For k=2, a=0,b=1,l=0,h=0! For k=4, l=1!
# So:
#   - On j=0: ANY combo of (a, b, l, h) is 0 at k=0 (safe!), flips wrap bit at k>=1!
#   - On j=1: ANY combo of (b, l, h) is 0 at k=0,1 (safe!), flips wrap bit at k>=2!
#   - On j=2: ANY combo of (l, h) is 0 at k=0,1,2,3 (safe!), flips wrap bit at k>=4!
#   - On j=3: ANY combo of (l, h) is 0 at k=0,1,2,3 (safe!), flips wrap bit at k>=4!
# Let's test ALL single-bit flips on j=0,1,2,3!
a_f = k & 1; b_f = (k >> 1) & 1; l_f = (k >> 2) & 1; h_f = (k >= 8).astype(np.int64)
# Note: in router.py at r=3,2,1,0, (l, h) is p(r) = (k+3-r)>>2, NOT raw k>>2!
# Even simpler: at r=0, p(0)=(k+3)>>2 (0 at k=0, 1 at k=1..4, 2 at k=5..8, 3 at k=9); b=(k>>1)&1 (0 at k=0,1); a=k&1 (0 at k=0)!
print('\n=== 1. Test FREE CX(flag, lane[0]) on j=0,1,2,3 (0.00 T!) ===')
w_nowrap0 = w_base ^ b_f # remove #44's b_f on j=0 first
for j, flgs in [
    (0, [('none', 0), ('a', a_f), ('b (#44)', b_f), ('a^b', a_f^b_f), ('l0', (k+3)>>2 & 1), ('h0', (k>=5).astype(np.int64))]),
    (1, [('b', b_f), ('l1', ((k+2)>>2) & 1), ('h1', (k>=6).astype(np.int64))]),
    (2, [('l2', ((k+1)>>2) & 1), ('h2', (k>=7).astype(np.int64))]),
    (3, [('l3', (k>>2) & 1), ('h3', h_f)]),
]:
    for fnm, fv in flgs:
        wt = (w_nowrap0 if j == 0 else w_base) ^ (np.asarray(fv, dtype=np.int64) << j)
        mn, chg = full_lp(wt, f'j={j} xor {fnm}')

print('\n=== 2. Test FREE j=7 carry tweaks (FIXED b=4, 0.00 T!) ===')
v6_rem = vs_hist[7]; y6 = y >> 1; s7 = ss[7]
for nm, c7 in [
    ('#44 v6', (d >> 7) & 1),
    ('v5', (d >> 6) & 1),
    ('v6^s7', ((d >> 7) & 1) ^ s7),
    ('v6^s6', ((d >> 7) & 1) ^ ss[6]),
    ('v6^s7^s6', ((d >> 7) & 1) ^ s7 ^ ss[6]),
    ('v6^s7^ref', ((d >> 7) & 1) ^ s7 ^ ref),
    ('v6^s6^ref', ((d >> 7) & 1) ^ ss[6] ^ ref),
    ('s7', s7),
    ('1^s7', 1 ^ s7),
    ('s6', ss[6]),
    ('1^s6', 1 ^ ss[6]),
    ('s7^s6', s7 ^ ss[6]),
    ('0', np.zeros_like(s7)),
    ('1', np.ones_like(s7)),
]:
    val = v6_rem - (1 - 2 * s7) * (((d >> 8) + c7) << 1)
    v7 = ((val + 4) & 7) - 4
    yc = y6 * 2 + (v7 >= 0).astype(np.int64)
    full_lp(observable(yc, k), f'j7 c={nm}')

print('\n=== 3. Test FREE j=5/j=4 using s_3/s_4 instead of ref=s_2 (0.00 T!) ===')
for nm, ref4_idx, ref5_idx in [
    ('j4:s3, j5:s2', 3, 2),
    ('j4:s2, j5:s4', 2, 4),
    ('j4:s2, j5:s3', 2, 3),
    ('j4:s3, j5:s4', 3, 4),
    ('j4:s3, j5:s3', 3, 3),
]:
    vt = vs_hist[4].copy(); yt = y >> 4
    s_loc = {2: ss[2], 3: ss[3]}
    for j in range(4, 8):
        s = (vt < 0).astype(np.int64); s_loc[j] = s
        hi = (d >> (j - 1)) & 1; low_b = (d >> max(0, j - 2)) & 1
        if j == 4: c = np.where(s == s_loc[ref4_idx], low_b, hi)
        elif j == 5: c = hi | (s ^ s_loc[ref5_idx] ^ low_b)
        elif j == 6: c = hi
        else: c = (d >> 7) & 1
        pos = 1 if j == 7 else 0
        val = vt - (1 - 2 * s) * (((d >> (j + pos)) + c) << pos)
        b = 1 << (10 - j - 1)
        vt = ((val + b) & (2 * b - 1)) - b
        yt = yt * 2 + (vt >= 0).astype(np.int64)
    full_lp(observable(yt, k), f'tail {nm}')
