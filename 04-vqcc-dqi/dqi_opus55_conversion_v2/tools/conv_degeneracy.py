# SPDX-License-Identifier: Apache-2.0
"""Run the grand-fusion converter's own word reference (quadratic-place deflation, block-source run) on the model
(N, D) of failing and control syndromes, and report every degenerate event (zero residue, leading zero, terminal).

usage: conv_degeneracy.py FIXED_INPUT_DIR SNAP.npz [--controls N]
"""
import sys, os, collections
import numpy as np
fixed = sys.argv[1]
for sub in ['runs/20261118T033800Z-dqi-block-source', 'runs/20261117T214100Z-dqi-direct-bezout', 'src/dqi_end', 'src/dqi_math']:
    sys.path.insert(0, os.path.join(fixed, sub))
import model as MM
import confluent_model as C
from quadratic import places, deflate, pad
from source_panel import M, add, divexact, mul, scale

d = np.load(sys.argv[2]); nf = int(d['nfail']); syn = d['syndromes']
nctl = int(sys.argv[sys.argv.index('--controls') + 1]) if '--controls' in sys.argv else 40

def model_ND(S70):
    S = [0] + [int(x) for x in S70]
    G, Yd = C.data(S)
    P, flags = C.extractor_conf(Yd, 15, check_w=False)
    N, D = C.synthesis(P, flags)
    return list(N) + [0] * (35 - len(N)), list(D) + [0] * (36 - len(D)), P, flags

def trace_conv(D, N, n=17):
    ev = []
    a = [M.sqrt(x) for x in D[1::2]]; Aev = [M.sqrt(x) for x in D[::2]]
    if not a[-1]: ev.append('a_lead_zero'); return ev
    qt = M.div(Aev[-1], a[-1]); bb = add(Aev, scale(a, qt))
    rr = [[M.sqrt(x) for x in N[::2][:-1]], [M.sqrt(x) for x in N[1::2]]]
    H = M.div(M.sqrt(N[-1]), a[-1]); rr[0] = pad(add(rr[0], scale(a[:-1], H)), n)
    for i in range((n - 1) // 2):
        if places[i].reduce(D) == (0, 0): ev.append(f'D_at_place{i}')
    nn = n; aa = a
    for i in range((n - 1) // 2):
        m = places[i]
        df, why = deflate(aa, bb, m)
        if why: ev.append(f'frame{i}:{why}'); return ev
        r, q, c, e = df
        if len(c) != nn - 1 or not c[-1]: ev.append(f'frame{i}:c_leading_zero(len {len(c)} vs {nn-1})')
        if not e or len(e) != nn - 2: ev.append(f'frame{i}:e_len {len(e)} vs {nn-2}')
        # quantities inverted or zero-tested by the place arithmetic
        for nm, val in (('r', r), ('q', q)):
            if tuple(val) == (0, 0) or (len(val) == 2 and not any(val)): ev.append(f'frame{i}:{nm}_zero')
        for k, x in enumerate(rr):
            try:
                h = m.quotient(m.reduce(x), m.reduce(c))
            except ZeroDivisionError:
                ev.append(f'frame{i}:h{k}_div0'); return ev
            if h == [0, 0]: ev.append(f'frame{i}:h{k}_zero')
        rr = [pad(divexact(add(x, mul(c, m.quotient(m.reduce(x), m.reduce(c)))), m.poly), nn - 2) for x in rr]
        aa, bb = c, e; nn -= 2
    if not bb or not bb[0]: ev.append('terminal_b0_zero')
    for k, x in enumerate(rr):
        if not x or not x[0]: ev.append(f'leaf_y{k}_zero')
    return ev

cnt = collections.Counter()
for lane in list(range(nf)) + list(range(nf, nf + nctl)):
    N, D, P, flags = model_ND(syn[lane])
    ev = trace_conv(D, N)
    tag = 'FAIL' if lane < nf else 'ctrl'
    if lane < nf or ev:
        print(tag, lane, 'flags', sorted(k for k, f in flags.items() if f), 'events', ev, flush=True)
    if lane >= nf:
        for e in ev: cnt[e.split(':')[-1]] += 1
print('control event counts', dict(cnt))
