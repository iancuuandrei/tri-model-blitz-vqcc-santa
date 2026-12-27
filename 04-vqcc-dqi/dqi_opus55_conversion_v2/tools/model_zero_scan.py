# SPDX-License-Identifier: Apache-2.0
"""Scan all model pivots (both slot pivots) for zeros on given lanes, under the model's layout options.
usage: model_zero_scan.py KIT_SRC SNAP.npz"""
import sys, os, importlib
import numpy as np
src = sys.argv[1]
sys.path.insert(0, os.path.join(src, 'dqi_end')); sys.path.insert(0, os.path.join(src, 'dqi_math'))
import model as M
d = np.load(sys.argv[2]); syn = d['syndromes']; nf = int(d['nfail'])
for layout in ('first', 'last'):
    os.environ['DQI_SINGLE'] = layout
    import confluent_model as C
    C = importlib.reload(C)
    print('layout', layout, 'SLOT_NODE', C.SLOT_NODE[:6], '...')
    for lane in list(range(nf)) + list(range(nf, nf + 30)):
        S = [0] + [int(x) for x in syn[lane]]
        G, Yd = C.data(S)
        P = [None] * 35; zeros = []
        s = 0
        while s < 35:
            a = C.SLOT_NODE[s]; double = s + 1 < 35 and C.SLOT_NODE[s + 1] == a
            Y, Yp = Yd[a]; n, dd, w = Y, (1, 0), Yp
            for sl in range(s):
                n, dd, w = C.old_step(P[sl], C.SLOT_NODE[sl], a, n, dd, w)
            if n == (0, 0): zeros.append(('n', s))
            if s >= 15 and n == (0, 0): n, dd = dd, n
            if n == (0, 0):
                break
            P[s] = M.head_coeffs(M.kmul(dd, M.kinv(n)), a)
            if double:
                c1 = P[s][1]
                Np, Dp = M.kmul(M.kadd(w, M.kscale(M.kmul(n, n), c1)), M.kinv(n)), n
                if Np == (0, 0): zeros.append(('Np', s + 1))
                if s + 1 >= 15 and Np == (0, 0): Np, Dp = Dp, Np
                if Np == (0, 0): break
                P[s + 1] = M.head_coeffs(M.kmul(Dp, M.kinv(Np)), a); s += 2
            else:
                s += 1
        early = [z for z in zeros if z[1] < 15]
        if lane < nf or early:
            print('  ', 'FAIL' if lane < nf else 'ctrl', lane, 'zeros', zeros[:6])
