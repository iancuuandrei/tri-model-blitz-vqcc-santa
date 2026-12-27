# SPDX-License-Identifier: Apache-2.0
"""Test 32-rotation and 33-rotation exact LP margins for BM_TAIL carry/rounding variants."""
import numpy as np, warnings
from scipy.optimize import linprog, OptimizeWarning
from oracle import words
from numeric import reference, frontend, main, M
from router import observable
from exception import offset, adjust
from folded import correction
import math

N = 3133452

def compute_all(mode):
    w_all = np.empty(N, np.int64)
    err_all = np.empty(N, np.int64)
    tol_all = np.empty(N, np.int64)
    for i in range(0, N, 131072):
        ix = slice(i, min(i + 131072, N))
        x = np.arange(ix.start + 1, ix.stop + 1, dtype=np.int64)
        k, q, p, u, y, r = words(x, 'root')
        d = 2 * q + 1
        num = ((1 << 27) + u) << 7
        if mode == 'curr':
            yy = y
        elif mode == 'ideal':
            yy = (2 * num + d) // (2 * d)
        elif mode == 'drop_j7_odd':
            # Non-restoring after j=6 has exact value in [y_hi, y_hi+2], midpoint is y_hi+1!
            yy = (y & ~1) | 1
        elif mode == 'ideal_even':
            yy = ((num + d) // (2 * d)) * 2
        elif mode == 'tail_bias1':
            # Same as main(q, u) but add +1 to v in j=7 or j=6? Check exact main with tweaked j=7 cin!
            v = (1 << 27) + u
            h = v // (2 * d)
            v = v - (2 * h + 1) * d
            yy = 2 * h + (v >= 0)
            for j in range(1, 8):
                s = (v < 0).astype(np.int64)
                if j == 2: ref = s
                a = (d >> (j - 1)) & 1
                b = (d >> max(0, j - 2)) & 1
                c = (s if j == 1 else 1 - s if j == 2 else np.where(s == ref, b, a) if j <= 4
                     else a | (s ^ ref ^ b) if j == 5 else a if j == 6 else ((d >> 7) & 1) ^ 0)
                if j == 7:
                    # Try exact half-round: add 1-2*s to d>>8? Wait: j=7 subtracts (1-2*s)*(((d>>8)+c)<<1)
                    # True d>>7 has bit 0 = (d>>7)&1; rounding adds (d>>6)&1? No, at j=7 p=1 shifts by 1.
                    c = ((d >> 7) & 1)
                    v -= (1 - 2 * s) * (((d >> 8) + c) << 1)
                else:
                    v -= (1 - 2 * s) * ((d >> j) + c)
                v = M._wrap(v, 10 - j)
                yy = yy * 2 + (v >= 0)
        elif mode == 'tail_exact_j7':
            # Run j=7 with NO p=1 truncation (full 3-bit width win=reg[0:3], cin=(d>>6)&1)!
            v = (1 << 27) + u
            h = v // (2 * d)
            v = v - (2 * h + 1) * d
            yy = 2 * h + (v >= 0)
            for j in range(1, 8):
                s = (v < 0).astype(np.int64)
                if j == 2: ref = s
                a = (d >> (j - 1)) & 1
                b = (d >> max(0, j - 2)) & 1
                c = (s if j == 1 else 1 - s if j == 2 else np.where(s == ref, b, a) if j <= 4
                     else a | (s ^ ref ^ b) if j == 5 else a if j == 6 else a)
                v -= (1 - 2 * s) * ((d >> j) + c)
                v = M._wrap(v, 10 - j)
                yy = yy * 2 + (v >= 0)
        elif mode == 'tail_exact_j67':
            # Also try c = b (rounding bit) at j=6,7
            v = (1 << 27) + u
            h = v // (2 * d)
            v = v - (2 * h + 1) * d
            yy = 2 * h + (v >= 0)
            for j in range(1, 8):
                s = (v < 0).astype(np.int64)
                if j == 2: ref = s
                a = (d >> (j - 1)) & 1
                b = (d >> max(0, j - 2)) & 1
                c = (s if j == 1 else 1 - s if j == 2 else np.where(s == ref, b, a) if j <= 4
                     else a | (s ^ ref ^ b) if j == 5 else (a ^ (s & (a ^ b))) if j == 6 else a)
                v -= (1 - 2 * s) * ((d >> j) + c)
                v = M._wrap(v, 10 - j)
                yy = yy * 2 + (v >= 0)
        tar, tol = reference(x)
        w = observable(yy, k)
        err = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tar).view(np.int64)
        w_all[ix] = w
        err_all[ix] = err
        tol_all[ix] = tol
    return w_all, err_all, tol_all

def solve_lp(w, err, tol, drop=0):
    n = 33 - drop
    ww = w >> drop if drop else w
    e = err.copy()
    if drop:
        e -= (w & ((1 << drop) - 1)) << 28
    trouble = tol - np.abs(e)
    cuts = set(range(256)) | set(np.argpartition(trouble, 300)[:300].tolist())
    cuts.update(np.linspace(0, N - 1, 200, dtype=int).tolist())
    for step in range(40):
        ix = np.array(sorted(cuts))
        A = ((ww[ix, None] >> np.arange(n)) & 1).astype(float)
        A = np.column_stack([A, np.ones(len(ix))])
        Aub = np.vstack([A, -A])
        bub = np.r_[tol[ix] - e[ix], tol[ix] + e[ix]] / (2**26)
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', category=OptimizeWarning)
            res = linprog(np.r_[np.zeros(n + 1), -1.0],
                          A_ub=np.column_stack([Aub, np.ones(len(Aub))]),
                          b_ub=bub, bounds=(None, None), method='highs-ds',
                          options={'threads': 1, 'parallel': False})
        assert res.success
        bound = -res.fun * (2**26)
        if bound < -5e7:
            return bound, int(bound), 0
        d = np.rint(res.x[:n] * (2**26)).astype(np.int64)
        b0 = int(np.rint(res.x[n] * (2**26)))
        # Fast chunked separation in numpy
        min_m = 1 << 62
        wx = 0
        bad_list = []
        # Precompute 3 tables of 2048
        dd = np.zeros(33, np.int64); dd[:n] = d
        t0 = np.zeros(2048, np.int64); t1 = np.zeros(2048, np.int64); t2 = np.zeros(2048, np.int64)
        for bit in range(11):
            t0[1<<bit:2<<bit] = t0[:1<<bit] + dd[bit]
            t1[1<<bit:2<<bit] = t1[:1<<bit] + dd[bit+11]
            t2[1<<bit:2<<bit] = t2[:1<<bit] + dd[bit+22]
        for i in range(0, N, 262144):
            sl = slice(i, min(i + 262144, N))
            ws = ww[sl]
            adj = b0 + t0[ws & 2047] + t1[(ws >> 11) & 2047] + t2[(ws >> 22) & 2047]
            gaps = tol[sl] - np.abs(e[sl] + adj)
            gm = int(gaps.min())
            if gm < min_m:
                min_m = gm; wx = i + int(gaps.argmin()) + 1
            bad = np.flatnonzero(gaps < int(bound) - 500)
            if len(bad):
                if len(bad) > 64:
                    bad = bad[np.argpartition(gaps[bad], 63)[:64]]
                bad_list.extend((i + bad).tolist())
        if not bad_list:
            chg = n / 4 * (0.56 * math.log2(2**64 * n / (math.pi * max(min_m, 1))) + 5.3) if min_m > 0 else 999.0
            return bound, min_m, chg
        cuts.update(bad_list[:150])
    return bound, min_m, 999.0

for mode in ['curr', 'ideal', 'drop_j7_odd', 'ideal_even', 'tail_exact_j7']:
    w, e, tol = compute_all(mode)
    for drop in (0, 1):
        b, m, chg = solve_lp(w, e, tol, drop=drop)
        print(f'{mode:16s} R={33-drop}: bound={b:13.1f}  margin={m:13d}  charge={chg:7.3f}', flush=True)
