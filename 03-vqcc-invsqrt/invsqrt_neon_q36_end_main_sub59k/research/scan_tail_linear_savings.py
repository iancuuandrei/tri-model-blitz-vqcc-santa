# SPDX-License-Identifier: Apache-2.0
"""Scan linearizing BM_TAIL j=5 (-2.50 T!), j=4 (-2.50 T!), j=3 (-2.50 T!) and j=7 (-2.00 T!)
for NET (Toffoli + rotation charge) win on ALL 3,133,452 legal inputs!
"""
import numpy as np, math, time
from pathlib import Path
from scipy.optimize import linprog
from router import observable

z = np.load(Path(__file__).resolve().parent / 'full_domain_cache.npz')
x = z['x']; k = z['k']; q = z['q']; d = z['d']
t_ref = z['t_ref']; tol = z['tol']; off_ang = z['off_ang']
v0 = z['v0']; y0 = z['y0']
tol_f = tol.astype(np.float64)

# Fast 25k screen subset (including WITNESS + worst regions) before full 3.13M check!
from angles import WITNESS
rng = np.random.default_rng(7)
sub_idx = np.unique(np.r_[np.array(WITNESS) - 1, np.arange(0, 2048), rng.integers(0, len(x), 20000)])

def eval_tail_cfg(cfg, idx=None):
    """cfg: dict mapping j -> (mode, param). Default = #44!"""
    if idx is not None:
        dd = d[idx]; v = v0[idx].copy(); y = y0[idx].copy()
    else:
        dd = d; v = v0.copy(); y = y0.copy()
    ref = np.zeros_like(v)
    s_prev = {}
    for j in range(1, 8):
        s = (v < 0).astype(np.int64)
        s_prev[j] = s
        hi = (dd >> (j - 1)) & 1
        low_b = (dd >> max(0, j - 2)) & 1
        if j == 2: ref = s.copy()
        if j in cfg:
            mode, code = cfg[j]
            if mode == 'lin':
                # code bits: 0:const, 1:hi, 2:low_b, 3:s, 4:ref
                c = np.full_like(s, code & 1)
                if code & 2: c ^= hi
                if code & 4: c ^= low_b
                if code & 8: c ^= s
                if code & 16: c ^= ref
                pos = 1 if j == 7 else 0
            elif mode == 'skip7':
                # Skip j=7 adder completely? (just take bit from v without add -> -2.00 T!)
                y = y * 2 + (v >= 0).astype(np.int64) # wait: v is BEFORE j=7!
                continue
        else:
            if j == 1: c = s
            elif j == 2: c = 1 - s
            elif j < 5: c = np.where(s == ref, low_b, hi)
            elif j == 5: c = hi | (s ^ ref ^ low_b)
            elif j == 6: c = hi
            else: c = (dd >> 7) & 1
            pos = 1 if j == 7 else 0
        val = v - (1 - 2 * s) * (((dd >> (j + pos)) + c) << pos)
        b = 1 << (10 - j - 1)
        v = ((val + b) & (2 * b - 1)) - b
        y = y * 2 + (v >= 0).astype(np.int64)
    return y

def quick_margin(y_sub):
    w = observable(y_sub, k[sub_idx])
    err = ((w.astype(np.uint64) << np.uint64(28)) + off_ang[sub_idx] - t_ref[sub_idx]).view(np.int64).astype(np.float64)
    ts = tol_f[sub_idx]
    act = np.linspace(0, len(sub_idx) - 1, 400, dtype=int)
    cols_arr = np.arange(33, dtype=np.int64)
    for _ in range(12):
        Aa = ((w[act, None] >> cols_arr) & 1).astype(np.float64)
        ea = err[act]; ta = ts[act]
        Aub = np.vstack([np.column_stack([Aa, np.ones(len(act))]), np.column_stack([-Aa, np.ones(len(act))])])
        bub = np.concatenate([ta - ea, ta + ea])
        c_obj = np.zeros(34); c_obj[-1] = -1.0
        res = linprog(c_obj, A_ub=Aub, b_ub=bub, bounds=[(None, None)] * 34, method='highs')
        if not res.success: return -1e18
        sol = res.x[:33]; mv = res.x[-1]
        if mv < 1e6: return mv
        pred = err + (((w[:, None] >> cols_arr) & 1).astype(np.float64) @ sol)
        sl = ts - np.abs(pred)
        mn = float(sl.min())
        if mn >= mv - 50.0: return mn
        bad = np.argsort(sl)[:40]
        act = np.unique(np.r_[act, bad])
    return mn

def full_margin(y_all):
    w = observable(y_all, k)
    err = ((w.astype(np.uint64) << np.uint64(28)) + off_ang - t_ref).view(np.int64).astype(np.float64)
    act = np.unique(np.r_[np.arange(0, 2048), np.linspace(0, len(x) - 1, 800, dtype=int)])
    cols_arr = np.arange(33, dtype=np.int64)
    for _ in range(20):
        Aa = ((w[act, None] >> cols_arr) & 1).astype(np.float64)
        ea = err[act]; ta = tol_f[act]
        Aub = np.vstack([np.column_stack([Aa, np.ones(len(act))]), np.column_stack([-Aa, np.ones(len(act))])])
        bub = np.concatenate([ta - ea, ta + ea])
        c_obj = np.zeros(34); c_obj[-1] = -1.0
        res = linprog(c_obj, A_ub=Aub, b_ub=bub, bounds=[(None, None)] * 34, method='highs')
        sol = res.x[:33]; mv = res.x[-1]
        t0_l = np.zeros(2048); t1_l = np.zeros(2048); t2_l = np.zeros(2048)
        for b in range(11):
            t0_l += ((np.arange(2048) >> b) & 1) * sol[b]
            t1_l += ((np.arange(2048) >> b) & 1) * sol[11 + b]
            t2_l += ((np.arange(2048) >> b) & 1) * sol[22 + b]
        pred = err + t0_l[w & 2047] + t1_l[(w >> 11) & 2047] + t2_l[(w >> 22) & 2047]
        sl = tol_f - np.abs(pred)
        mn = float(sl.min())
        if mn >= mv - 20.0:
            chg = 33 / 4.0 * (0.56 * math.log2(2**64 * 33 / (math.pi * mn)) + 5.3) if mn > 0 else float('inf')
            return mn, chg
        viol = np.flatnonzero(sl < mv - 1.0)
        pick = viol[np.argpartition(sl[viol], 80)[:80]] if len(viol) > 80 else viol
        act = np.unique(np.r_[act, pick])
    return mn, float('inf')

base_chg = 234.491391
print('=== 1. Linearize j=5 (saves 2.50 T!!): test all 32 affine carries ===')
best5 = []
for code in range(32):
    m = quick_margin(eval_tail_cfg({5: ('lin', code)}, sub_idx))
    if m > 20e6:
        best5.append((m, code))
best5.sort(reverse=True)
print(f'  j=5 survivors >20M: {[(code, round(m/1e6, 2)) for m, code in best5[:6]]}', flush=True)
for m_q, code in best5[:3]:
    mn, chg = full_margin(eval_tail_cfg({5: ('lin', code)}))
    net = (chg - base_chg) - 2.50
    print(f'  FULL j=5 lin code={code:2d}: margin={mn:>12.1f}, chg={chg:.4f} (delta_chg={chg-base_chg:+.4f}, T_save=-2.50 -> NET={net:+.4f} T-eq!!)', flush=True)

print('\n=== 2. Linearize j=4 (saves 2.50 T!!): test all 32 affine carries ===')
best4 = []
for code in range(32):
    m = quick_margin(eval_tail_cfg({4: ('lin', code)}, sub_idx))
    if m > 20e6:
        best4.append((m, code))
best4.sort(reverse=True)
print(f'  j=4 survivors >20M: {[(code, round(m/1e6, 2)) for m, code in best4[:6]]}', flush=True)
for m_q, code in best4[:3]:
    mn, chg = full_margin(eval_tail_cfg({4: ('lin', code)}))
    net = (chg - base_chg) - 2.50
    print(f'  FULL j=4 lin code={code:2d}: margin={mn:>12.1f}, chg={chg:.4f} (delta_chg={chg-base_chg:+.4f}, T_save=-2.50 -> NET={net:+.4f} T-eq!!)', flush=True)

print('\n=== 3. Linearize j=3 (saves 2.50 T!!): test all 32 affine carries ===')
best3 = []
for code in range(32):
    m = quick_margin(eval_tail_cfg({3: ('lin', code)}, sub_idx))
    if m > 20e6:
        best3.append((m, code))
best3.sort(reverse=True)
print(f'  j=3 survivors >20M: {[(code, round(m/1e6, 2)) for m, code in best3[:6]]}', flush=True)
for m_q, code in best3[:2]:
    mn, chg = full_margin(eval_tail_cfg({3: ('lin', code)}))
    net = (chg - base_chg) - 2.50
    print(f'  FULL j=3 lin code={code:2d}: margin={mn:>12.1f}, chg={chg:.4f} (delta_chg={chg-base_chg:+.4f}, T_save=-2.50 -> NET={net:+.4f} T-eq!!)', flush=True)

print('\n=== 4. Test BOTH j=4 AND j=5 linearized (saves 5.00 T!!)! ===')
if best4 and best5:
    for _, c4 in best4[:3]:
        for _, c5 in best5[:3]:
            m = quick_margin(eval_tail_cfg({4: ('lin', c4), 5: ('lin', c5)}, sub_idx))
            if m > 15e6:
                mn, chg = full_margin(eval_tail_cfg({4: ('lin', c4), 5: ('lin', c5)}))
                net = (chg - base_chg) - 5.00
                print(f'  FULL j=4({c4})+j=5({c5}): margin={mn:>12.1f}, chg={chg:.4f} (delta_chg={chg-base_chg:+.4f}, T_save=-5.00 -> NET={net:+.4f} T-eq!!)', flush=True)

print('\n=== 5. Test j=6 affine carries (0 T change, maybe BIGGER margin?!) ===')
for code in range(32):
    m = quick_margin(eval_tail_cfg({6: ('lin', code)}, sub_idx))
    if m > 73e6:
        mn, chg = full_margin(eval_tail_cfg({6: ('lin', code)}))
        print(f'  FULL j=6 code={code:2d}: margin={mn:>12.1f}, chg={chg:.4f} (delta={chg-base_chg:+.4f} T-eq!)', flush=True)
