# SPDX-License-Identifier: Apache-2.0
"""Relate the circuit's extractor inverse sources (probe_extract_inverses.py) to the word model's node quantities.
usage: relate_pivots.py KIT_SRC SOURCES.npz"""
import sys, os, collections
import numpy as np
src = sys.argv[1]
sys.path.insert(0, os.path.join(src, 'dqi_end')); sys.path.insert(0, os.path.join(src, 'dqi_math'))
import model as M
import confluent_model as C
d = np.load(sys.argv[2]); labels = list(d['labels']); vals = d['values']; syn = d['syndromes']; nf = int(d['nfail'])
L = syn.shape[0]
def K(v): return (int(v) & 4095, int(v) >> 12)
def pivots(Yd, j_min=15):
    P = [None] * 35; out = {}
    Y0 = Yd[0][0]; P[0] = M.head_coeffs(M.kinv(Y0), 0)
    for a in range(1, 18):
        s = 2 * a - 1; Y, Yp = Yd[a]; n, dd, w = Y, (1, 0), Yp; nz, dz = Yp, (0, 0)
        olds = [(0, 0)] + [(sl, C.SLOT_NODE[sl]) for sl in range(1, s)]
        for sl, on in olds:
            n, dd, w, nz, dz = C.old_step(P[sl], on, a, n, dd, w, nz, dz)
        out[a] = dict(n=n, d=dd, w=w)
        if s >= j_min and n == (0, 0): n, dd = dd, n
        if n == (0, 0):
            for b in range(s, 35): P[b] = (0, 0)
            continue
        x1 = M.kmul(dd, M.kinv(n)); P[s] = M.head_coeffs(x1, a); c1 = P[s][1]
        Np = M.kmul(M.kadd(w, M.kscale(M.kmul(n, n), c1)), M.kinv(n)); Dp = n
        out[a].update(Np=Np, c1=c1)
        if s + 1 >= j_min and Np == (0, 0): Np, Dp = Dp, Np
        P[s + 1] = M.head_coeffs(M.kmul(Dp, M.kinv(Np)), a) if Np != (0, 0) else (0, 0)
    return out
models = []
for lane in range(L):
    S = [0] + [int(x) for x in syn[lane]]
    G, Yd = C.data(S)
    models.append(pivots(Yd))
for a in (1, 2, 4, 7):
    row = vals[labels.index(f'pivot_a{a}')]
    # ratio circuit / model n per lane
    ratios = []
    for lane in range(nf, L):
        n = models[lane][a]['n']; c = K(row[lane])
        ratios.append(M.kmul(c, M.kinv(n)) if n != (0, 0) and c != (0, 0) else None)
    cnt = collections.Counter(ratios)
    print(f'node {a}: circuit/model-n ratio over controls: {len(cnt)} distinct; most common {cnt.most_common(3)}')
    # same for d and w
    for key in ('d', 'w'):
        rr = collections.Counter()
        for lane in range(nf, L):
            m = models[lane][a][key]; c = K(row[lane])
            rr[M.kmul(c, M.kinv(m)) if m != (0, 0) and c != (0, 0) else None] += 1
        print(f'    circuit/model-{key}: {len(rr)} distinct; top {rr.most_common(2)}')

# GF(2)-affine fit: circuit bits = A [model n | d | w | Y | Yp | 1] over control lanes (node a)
def bitsK(x):
    return [(x[0] >> i) & 1 for i in range(12)] + [(x[1] >> i) & 1 for i in range(12)]
def gf2_solve(Xrows, y):
    # find a with X a = y over GF(2) (rows as int masks); return a or None
    n = len(Xrows[0]) if False else None
    piv = {}
    for r, b in zip(Xrows, y):
        while r:
            p = r.bit_length() - 1
            if p not in piv:
                piv[p] = (r, b); break
            pr, pb = piv[p]; r ^= pr; b ^= pb
        else:
            if b: return None
    return piv
for a in (1, 2, 4, 7):
    row = vals[labels.index(f'pivot_a{a}')]
    feats = []
    for lane in range(L):
        m = models[lane][a]
        S = [0] + [int(x) for x in syn[lane]]
        G, Yd = C.data(S)
        f = bitsK(m['n']) + bitsK(m['d']) + bitsK(m['w']) + bitsK(Yd[a][0]) + bitsK(Yd[a][1]) + [1]
        feats.append(sum(b << i for i, b in enumerate(f)))
    ok = 0
    for bit in range(24):
        y = [(int(row[lane]) >> bit) & 1 for lane in range(nf, L)]
        if gf2_solve(feats[nf:], y) is not None: ok += 1
    print(f'node {a}: GF(2)-affine fit from (n,d,w,Y,Yp) explains {ok}/24 circuit bits')
