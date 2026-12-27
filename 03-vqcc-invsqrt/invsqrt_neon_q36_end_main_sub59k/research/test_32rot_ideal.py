# SPDX-License-Identifier: Apache-2.0
"""Test 32-rot and 33-rot LP with ideal MAIN rounding (fixing x=1..3 clamp!) and BM_TAIL rounding tweaks."""
import numpy as np, warnings, math
from scipy.optimize import linprog, OptimizeWarning
from oracle import words
from numeric import reference, M
from router import observable
from exception import offset

N = 3133452

def run_lp(w, err, tol, drop=0):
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
            return bound, int(bound), 0, 0
        d = np.rint(res.x[:n] * (2**26)).astype(np.int64)
        b0 = int(np.rint(res.x[n] * (2**26)))
        min_m = 1 << 62; wx = 0; bad_list = []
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
            return bound, min_m, chg, wx
        cuts.update(bad_list[:150])
    return bound, min_m, 999.0, wx

for mode in ['ideal_clamped', 'ideal_even_k0', 'y_plus1_bias']:
    w_all = np.empty(N, np.int64)
    err_all = np.empty(N, np.int64)
    tol_all = np.empty(N, np.int64)
    for i in range(0, N, 131072):
        ix = slice(i, min(i + 131072, N))
        x = np.arange(ix.start + 1, ix.stop + 1, dtype=np.int64)
        k, q, p, u, y, r = words(x, 'root')
        d = 2 * q + 1
        num = ((1 << 27) + u) << 7
        if mode == 'ideal_clamped':
            yy = np.minimum((2 * num + d) // (2 * d), (1 << 26) - 1)
            if i == 0: yy[:3] = y[:3]
        elif mode == 'ideal_even_k0':
            yy = np.minimum((2 * num + d) // (2 * d), (1 << 26) - 1)
            if i == 0: yy[:3] = y[:3]
            # Round to nearest even ONLY for k==0 (where bit 0 is dropped!)
            yy_even = np.minimum(((num + d) // (2 * d)) * 2, (1 << 26) - 2)
            yy = np.where(k == 0, yy_even, yy)
        elif mode == 'y_plus1_bias':
            # Same as curr, but add +1 to y? No, check main(q, u) with bias in j=6/j=7 (floor((2*num + 0)/(2*d)) vs +d)
            # Wait: exact floor(num / d) = non-restoring floor!
            yy = np.minimum(num // d, (1 << 26) - 1)
            if i == 0: yy[:3] = y[:3]
        tar, tol = reference(x)
        w = observable(yy, k)
        err = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tar).view(np.int64)
        w_all[ix] = w; err_all[ix] = err; tol_all[ix] = tol
    for drop in (0, 1):
        b, m, chg, wx = run_lp(w_all, err_all, tol_all, drop=drop)
        print(f'{mode:16s} R={33-drop}: bound={b:12.1f}  margin={m:12d}  charge={chg:7.3f}  worst_x={wx}', flush=True)
