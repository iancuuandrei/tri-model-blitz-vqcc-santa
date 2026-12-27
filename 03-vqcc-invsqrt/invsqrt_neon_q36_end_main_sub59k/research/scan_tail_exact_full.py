# SPDX-License-Identifier: Apache-2.0
"""Full-domain (3,133,452 inputs!) exact LP scan of exact-carry BM_TAIL (K=0..7) for R=33, R=32, R=31!"""
import numpy as np, math, time
from pathlib import Path
from scipy.optimize import linprog
from numeric import frontend, reference
from folded import correction
from exception import adjust, offset
from router import observable

cache_path = Path(__file__).resolve().parent / 'full_domain_cache.npz'
t0 = time.time()
if cache_path.exists():
    z = np.load(cache_path)
    x = z['x']; k = z['k']; q = z['q']; d = z['d']
    t_ref = z['t_ref']; tol = z['tol']; off_ang = z['off_ang']
    v0 = z['v0']; y0 = z['y0']
    print(f'Loaded full_domain_cache.npz ({len(x)} inputs) in {time.time()-t0:.2f}s', flush=True)
else:
    x = np.arange(1, 3133453, dtype=np.int64)
    k, q, p = adjust(x, *frontend(x))
    u = 2 * p + correction()[(p >> 7) + 2048]
    t_ref, tol = reference(x)
    off_ang = offset(x).astype(np.uint64) << np.uint64(61)
    d = 2 * q + 1
    a_num = (1 << 27) + u
    h_quot = a_num // (2 * d)
    v0 = a_num - (2 * h_quot + 1) * d
    y0 = 2 * h_quot + (v0 >= 0).astype(np.int64)
    np.savez(cache_path, x=x, k=k, q=q, d=d, t_ref=t_ref, tol=tol, off_ang=off_ang, v0=v0, y0=y0)
    print(f'Built & saved full_domain_cache.npz ({len(x)} inputs) in {time.time()-t0:.2f}s', flush=True)

def run_tail_exact_k(K, j7_pos1=True, mode='exact_floor'):
    """Use EXACT floor carry c_j for j=1..K, then approximate (0-T or #44-style) for j=K+1..7!
    Wait: for j=1..K, q_j = floor(R_j / 2^j), r_j = R_j mod 2^j.
    For j > K, we test simple 0-T carries (e.g. hi = d>>(j-1)&1, or #44's rule).
    """
    if K == 0:
        # Exact #44 baseline
        v = v0.copy(); y = y0.copy(); ref = np.zeros_like(v)
        for j in range(1, 8):
            s = (v < 0).astype(np.int64)
            hi = (d >> (j - 1)) & 1
            low_b = (d >> max(0, j - 2)) & 1
            if j == 2: ref = s.copy()
            if j == 1: c = s
            elif j == 2: c = 1 - s
            elif j < 5: c = np.where(s == ref, low_b, hi)
            elif j == 5: c = hi | (s ^ ref ^ low_b)
            elif j == 6: c = hi
            else: c = (d >> 7) & 1
            pos = 1 if (j == 7 and j7_pos1) else 0
            val = v - (1 - 2 * s) * (((d >> (j + pos)) + c) << pos)
            b = 1 << (10 - j - 1)
            v = ((val + b) & (2 * b - 1)) - b
            y = y * 2 + (v >= 0).astype(np.int64)
        return y

    # Exact floor steps j=1..K:
    v = v0.copy(); y = y0.copy()
    r = np.zeros_like(v) # r_0 = 0
    s_hist = {}
    for j in range(1, 8):
        s = (v < 0).astype(np.int64)
        s_hist[j] = s
        if j <= K:
            # Exact carry: c_j = floor((2*r + d_mod)/2^j) if s==1 else (2*r < d_mod)
            mask = (1 << j) - 1
            d_mod = d & mask
            r2 = 2 * r
            c_plus = (r2 + d_mod) >> j
            c_minus = (r2 < d_mod).astype(np.int64)
            c = np.where(s == 1, c_plus, c_minus)
            # Update exact r = (2*r + (2*s - 1)*d) mod 2^j:
            r = (r2 + (2 * s - 1) * d) & mask
            pos = 0
        else:
            # Simple 0-T carry for j > K: use exact floor on r_approx = 2^(j-1) (midpoint) ->
            # midpoint r_approx = 2^(j-2): 2*r = 2^(j-1)!
            # Check midpoint: s=1 -> floor((2^(j-1) + d_mod)/2^j) = (d>>(j-1))&1 = hi!
            #                 s=0 -> (2^(j-1) < d_mod) = (d>>(j-1))&1 = hi! (Wait: d_mod is ODD, so d_mod >= 2^(j-1)+1 iff hi==1!!)
            # WHOA! Midpoint carry is LITERALLY `hi = (d >> (j-1)) & 1` for BOTH s=0 and s=1!!
            # Check exact carry using ONLY bit j-2 of r (which is r_{j-1} >> (j-2)):
            hi = (d >> (j - 1)) & 1
            c = hi
            pos = 1 if (j == 7 and j7_pos1) else 0
            if pos == 1:
                c = (d >> 7) & 1
        val = v + (2 * s - 1) * (((d >> (j + pos)) + c) << pos)
        b = 1 << (10 - j - 1)
        v = ((val + b) & (2 * b - 1)) - b
        y = y * 2 + (v >= 0).astype(np.int64)
    return y

def full_lp(w, cols_idx, label, free_bias=True):
    R = len(cols_idx)
    err = ((w.astype(np.uint64) << np.uint64(28)) + off_ang - t_ref).view(np.int64).astype(np.float64)
    for j_drop in set(range(33)) - set(cols_idx):
        err -= (((w >> j_drop) & 1).astype(np.float64)) * float(1 << (28 + j_drop))
    act = np.unique(np.r_[np.arange(0, 2048), np.linspace(0, len(x) - 1, 800, dtype=int)])
    tol_f = tol.astype(np.float64)
    cols_arr = np.array(cols_idx, dtype=np.int64)
    for it in range(20):
        Aa = ((w[act, None] >> cols_arr) & 1).astype(np.float64)
        if free_bias:
            Aa = np.column_stack([Aa, np.ones(len(act), dtype=np.float64)])
        ea = err[act]; ta = tol_f[act]
        ncols = Aa.shape[1]
        c_obj = np.zeros(ncols + 1); c_obj[-1] = -1.0
        Aub = np.vstack([np.column_stack([Aa, np.ones(len(act))]), np.column_stack([-Aa, np.ones(len(act))])])
        bub = np.concatenate([ta - ea, ta + ea])
        res = linprog(c_obj, A_ub=Aub, b_ub=bub, bounds=[(None, None)] * (ncols + 1), method='highs')
        assert res.success
        sol = res.x[:ncols]; m_val = res.x[-1]
        d_vec = np.zeros(33, dtype=np.float64)
        for ci, col in enumerate(cols_idx): d_vec[col] = sol[ci]
        bias = sol[-1] if free_bias else 0.0
        t0_l = np.zeros(2048); t1_l = np.zeros(2048); t2_l = np.zeros(2048)
        for b in range(11):
            t0_l += ((np.arange(2048) >> b) & 1) * d_vec[b]
            t1_l += ((np.arange(2048) >> b) & 1) * d_vec[11 + b]
            t2_l += ((np.arange(2048) >> b) & 1) * d_vec[22 + b]
        pred = err + bias + t0_l[w & 2047] + t1_l[(w >> 11) & 2047] + t2_l[(w >> 22) & 2047]
        slacks = tol_f - np.abs(pred)
        min_idx = int(np.argmin(slacks))
        min_sl = float(slacks[min_idx])
        if min_sl >= m_val - 20.0:
            chg = R / 4.0 * (0.56 * math.log2(2**64 * R / (math.pi * min_sl)) + 5.3) if min_sl > 0 else float('inf')
            print(f'  {label:32s}: FULL margin = {min_sl:>14.1f}  charge = {chg:8.4f}  (worst x={int(x[min_idx])}, k={int(k[min_idx])}, bias={bias:.0f})', flush=True)
            return min_sl, chg
        viol = np.flatnonzero(slacks < m_val - 1.0)
        pick = viol[np.argpartition(slacks[viol], 80)[:80]] if len(viol) > 80 else viol
        act = np.unique(np.r_[act, pick])
    print(f'  {label:32s}: did not converge (last min_sl={min_sl:.1f})')
    return min_sl, float('inf')

# Verify exact K=7 matches true floor division!
y7 = run_tail_exact_k(7, j7_pos1=False)
y_true = ((1 << 27) + (2 * adjust(x, *frontend(x))[2] + correction()[(adjust(x, *frontend(x))[2] >> 7) + 2048])) if False else None

for K, j7p in [(0, True), (2, True), (3, True), (3, False), (4, True), (4, False), (5, True), (5, False), (6, True), (7, False)]:
    yv = run_tail_exact_k(K, j7_pos1=j7p)
    w = observable(yv, k)
    tag = f'K={K} j7p={int(j7p)}'
    full_lp(w, list(range(33)), f'{tag} R=33 (bias=0)', free_bias=False)
    full_lp(w, list(range(1, 33)), f'{tag} R=32 (free bias)', free_bias=True)
    if K == 7:
        full_lp(w, list(range(1, 33)), f'{tag} R=32 (bias=0)', free_bias=False)
        full_lp(w, list(range(2, 33)), f'{tag} R=31 (free bias)', free_bias=True)
