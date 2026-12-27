# SPDX-License-Identifier: Apache-2.0
"""Exact all-x head-width test for the record-like MAIN division N = 2^27 + U by d (m=7, d = 257..511).

For each exact row t, R_t = (N mod d 2^(t+1)) - d 2^t lies in [-d 2^t, d 2^t). The sign of R_t is the control of
row t-1 (a quotient digit). A head that holds only R_t mod 2^W on W field wires needs sign(R_t) as a function of
(d, top m bits of R_t mod 2^W). Report, per t and W, the smallest m (or 'none') for which this holds on every x,
plus the actual range of R_t given d (spread), which is what makes implicit digits possible.
"""
import os, sys, numpy as np
D = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'bm_word.npz'))
u, v = D['u'].astype(np.int64), D['v'].astype(np.int64)
d = 2 * (v + 128) + 1
N = (1 << 27) + u
def isfun(key, t):
    key = key - key.min()
    n1 = np.bincount(key, weights=t, minlength=int(key.max()) + 1)
    n = np.bincount(key, minlength=int(key.max()) + 1)
    return int(np.sum((n1 > 0) & (n1 < n))), int(np.sum(n > 0))


def isfun_old(key, t):
    o = np.argsort(key, kind='stable'); ks, ts = key[o], t[o]
    st = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    return int(np.sum(np.minimum.reduceat(ts, st) != np.maximum.reduceat(ts, st))), len(st)
print('N range', N.min() - (1 << 27), N.max() - (1 << 27))
for t in range(int(sys.argv[1]) if len(sys.argv) > 1 else 16, int(sys.argv[2]) if len(sys.argv) > 2 else 8, -1):
    R = (N % (d << (t + 1))) - (d << t)
    s = (R < 0).astype(np.int64)
    # spread of R given d
    sp = []
    for dv in (257, 341, 383, 427, 511):
        m = d == dv
        if m.any():
            sp.append(f'd{dv}:[{R[m].min() >> t},{R[m].max() >> t}]')
    line = [f't={t:2d} |R|<d2^{t}: bits {int(np.abs(R).max()).bit_length() + 1}']
    for W in (24, 23, 22, 21):
        Rm = R & ((1 << W) - 1)
        best = None
        for m in range(0, min(W, 13) + 1):
            c, n = isfun(v * (1 << m) + (Rm >> (W - m)), s)
            if c == 0:
                best = (m, n)
                break
        line.append(f'W{W}: m={best[0] if best else "none"}' + (f'({best[1]} keys)' if best else ''))
    print('  '.join(line), ' spread/2^t', ' '.join(sp), flush=True)
