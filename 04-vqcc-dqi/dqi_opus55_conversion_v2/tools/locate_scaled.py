# SPDX-License-Identifier: Apache-2.0
"""Find model words up to a per-lane scale (the projective gauge lambda) in the 70 syndrome registers of a snapshot.
usage: locate_scaled.py SNAP.npz BOUNDARY KIT_SRC_DIR"""
import sys, os, collections
import numpy as np
snap, boundary, src = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, os.path.join(src, 'dqi_end')); sys.path.insert(0, os.path.join(src, 'dqi_math'))
import model as M
import confluent_model as C
d = np.load(snap); nf = int(d['nfail']); syn = d['syndromes']; q = d['q_' + boundary]
bits = np.unpackbits(np.ascontiguousarray(q).view(np.uint8).reshape(q.shape[0], 32), axis=-1, bitorder='little')
ids = d['syn_ids']
L = syn.shape[0]
W = np.zeros((70, L), dtype=np.int64)
for r in range(70):
    for j in range(12):
        W[r] |= bits[ids[12 * r + j]].astype(np.int64) << j
model = {}
for lane in range(L):
    S = [0] + [int(x) for x in syn[lane]]
    G, Yd = C.data(S)
    P, flags = C.extractor_conf(Yd, 15, check_w=False)
    N, D = C.synthesis(P, flags)
    D = list(D) + [0] * (36 - len(D)); N = list(N) + [0] * (35 - len(N))
    for k, w in enumerate(N): model.setdefault(f'N{k}', [0]*L)[lane] = w
    for k, w in enumerate(D): model.setdefault(f'D{k}', [0]*L)[lane] = w
ctrl = range(nf, L)
groups = collections.defaultdict(list)
for r in range(70):
    for name, vals in model.items():
        rho = []
        ok = True
        for lane in ctrl:
            mv = vals[lane]; wv = int(W[r, lane])
            if mv == 0:
                if wv != 0: ok = False; break
                rho.append(-1); continue
            rho.append(M.div(wv, mv) if wv else 0)
        if ok:
            groups[tuple(rho)].append((r, name))
best = sorted(groups.items(), key=lambda kv: -len(kv[1]))[:3]
for rho, members in best:
    print(len(members), 'members; lambda[:6] =', rho[:6])
    print('   ', members[:80])
