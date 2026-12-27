# SPDX-License-Identifier: Apache-2.0
"""MAIN head theorem, m=6 vs m=7, on the ideal dividend N = round(2^27/(1+u)) (u = sqrt(n)/c - 1), optional cap
N <= 2^27 + 2^20 - 1 (m=6) to remove the perfect-square boundary.  For each row control sign(R_t) and field width W:
least b such that sign = f(v, top b bits of R mod 2^W) (searched up to b=W), else collisions."""
import math, sys, os
import numpy as np
import m6
m = int(sys.argv[1]); cap = len(sys.argv) > 2 and sys.argv[2] == 'cap'
Ws = (22, 23, 24, 25)
C = m6.chain(); n = C['n']
if m == 6:
    d = C['d']; v = C['v']; N = m6.ideal_N(n, d)
else:
    Q = m6.isqrt_np(n >> 6); d = 2 * Q + 1; v = Q - 128
    cache = os.path.join('analysis', 'idealN_m7.npy')
    if os.path.exists(cache): N = np.load(cache)
    else:
        key = n * 512 + (d - 257); uk, inv = np.unique(key, return_inverse=True)
        out = np.empty(len(uk), np.int64)
        for i, kk in enumerate(uk.tolist()):
            nn, dd = kk >> 9, (kk & 511) + 257
            r = math.isqrt((4 << (2 * 27 + 4)) * dd * dd // nn)   # round(2^29 d / sqrt n)
            out[i] = (r + 1) >> 1
        N = out[inv]; np.save(cache, N)
if cap:
    lim = (1 << 27) + (1 << (27 - (m - 0) + 0)) // (1 << 0)
    lim = (1 << 27) + (1 << (20 if m == 6 else 19)) - 1
    N = np.minimum(N, lim)
print(f'm={m} cap={cap}: d in [{d.min()},{d.max()}], N-2^27 in [{(N - (1 << 27)).min()}, {(N - (1 << 27)).max()}]', flush=True)
fitbits = 9 if m == 6 else 10
for t in range(20 if m == 6 else 19, 12, -1):
    R = (N % (d << (t + 1))) - (d << t)
    s = (R < 0).astype(np.int64)
    out = [f't={t:2d} fits {t + fitbits}b P1={s.mean():.3f}']
    for W in Ws:
        Rm = R & ((1 << W) - 1)
        res = None
        for b in range(0, W + 1):
            key = v.astype(np.int64) * (1 << b) + (Rm >> (W - b))
            c, nk, xs = m6.collisions(key, s)
            if c == 0:
                res = f'b={b}'; break
            last = (c, xs)
        out.append(f'W{W}:{res if res else "NONE(%d keys,%d x)" % last}')
    print('  '.join(out), flush=True)
