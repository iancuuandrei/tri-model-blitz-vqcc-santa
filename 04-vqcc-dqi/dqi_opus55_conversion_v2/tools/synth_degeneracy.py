# SPDX-License-Identifier: Apache-2.0
"""Check the synthesis closings' divisors D_old(alpha_node) (unguarded GF(2^24) divisions, fused_crt_synthesis
emit_closing) and other node residues on the model trajectory of failing and control lanes.
usage: synth_degeneracy.py KIT_SRC SNAP.npz [--controls N]"""
import sys, os, collections
import numpy as np
src = sys.argv[1]
sys.path.insert(0, os.path.join(src, 'dqi_end')); sys.path.insert(0, os.path.join(src, 'dqi_math'))
import model as M
import confluent_model as C
d = np.load(sys.argv[2]); nf = int(d['nfail']); syn = d['syndromes']
nctl = int(sys.argv[sys.argv.index('--controls') + 1]) if '--controls' in sys.argv else 40
for lane in list(range(nf)) + list(range(nf, nf + nctl)):
    S = [0] + [int(x) for x in syn[lane]]
    G, Yd = C.data(S)
    P, flags = C.extractor_conf(Yd, 15, check_w=False)
    if (flags.get(34, False) != flags.get(33, False)) if C.SEED_XOR else flags.get(34, False):
        N, D = [0], [0, 1]
    else:
        N, D = [1], [P[34][0], P[34][1]]
    ev = []
    for s in range(33, -1, -1):
        a = C.SLOT_NODE[s]
        dv = M.pevalK(D, M.alpha(a))
        nv = M.pevalK(N, M.alpha(a))
        if dv == (0, 0): ev.append(f'D_old(alpha_{a})=0 at slot {s}')
        if nv == (0, 0): ev.append(f'N_old(alpha_{a})=0 at slot {s}')
        if tuple(P[s]) == (0, 0): ev.append(f'P[{s}]=0')
        N, D = D, M.padd(M.pmul(C.q(a), N), M.pmul(list(P[s]), D))
    # extractor-side: zero heads / zero node values
    zh = [s for s in range(35) if tuple(P[s]) == (0, 0)]
    zy = [a for a in C.NODES if Yd[a][0] == (0, 0)]
    zyd = [a for a in C.NODES if Yd[a][1] == (0, 0)]
    if lane < nf or ev or zy or zyd:
        print('FAIL' if lane < nf else 'ctrl', lane, 'flags', sorted(k for k, f in flags.items() if f), 'events', ev,
              'zeroY', zy, 'zeroYd', zyd, flush=True)
