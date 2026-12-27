# SPDX-License-Identifier: Apache-2.0
"""Model pivots (confluent_model.py) per node for given lanes: n (own slot 1 pivot), Np (own slot 2), and node data.
usage: model_pivots.py KIT_SRC SNAP.npz lane[:node] ..."""
import sys, os
import numpy as np
src = sys.argv[1]
sys.path.insert(0, os.path.join(src, 'dqi_end')); sys.path.insert(0, os.path.join(src, 'dqi_math'))
import model as M
import confluent_model as C
d = np.load(sys.argv[2]); syn = d['syndromes']
# instrumented copy of extractor_conf recording pivots
def pivots(Yd, j_min=15):
    P = [None] * 35; out = {}
    Y0 = Yd[0][0]; P[0] = M.head_coeffs(M.kinv(Y0), 0); out[0] = dict(Y0=Y0)
    for a in range(1, 18):
        s = 2 * a - 1; Y, Yp = Yd[a]; n, d, w = Y, (1, 0), Yp; nz, dz = Yp, (0, 0)
        olds = [(0, 0)] + [(sl, C.SLOT_NODE[sl]) for sl in range(1, s)]
        for sl, on in olds:
            n, d, w, nz, dz = C.old_step(P[sl], on, a, n, d, w, nz, dz)
        rec = dict(n=n, d=d, w=w)
        if s >= j_min and n == (0, 0): n, d = d, n
        x1 = M.kmul(d, M.kinv(n)); P[s] = M.head_coeffs(x1, a); c1 = P[s][1]
        Np = M.kmul(M.kadd(w, M.kscale(M.kmul(n, n), c1)), M.kinv(n)); Dp = n
        rec.update(Np=Np, c1=c1, P=P[s])
        if s + 1 >= j_min and Np == (0, 0): Np, Dp = Dp, Np
        P[s + 1] = M.head_coeffs(M.kmul(Dp, M.kinv(Np)), a) if Np != (0, 0) else (0, 0)
        out[a] = rec
    return out
for arg in sys.argv[3:]:
    lane = int(arg.split(':')[0])
    S = [0] + [int(x) for x in syn[lane]]
    G, Yd = C.data(S)
    pv = pivots(Yd)
    nodes = [int(arg.split(':')[1])] if ':' in arg else range(1, 18)
    for a in nodes:
        r = pv[a]
        print(f'lane {lane} node {a}: n={r["n"]} d={r["d"]} w={r["w"]} Np={r["Np"]} c1={r["c1"]}  Y={Yd[a][0]} Yp={Yd[a][1]}')
