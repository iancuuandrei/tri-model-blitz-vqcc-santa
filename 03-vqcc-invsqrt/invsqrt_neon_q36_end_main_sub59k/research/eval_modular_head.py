# SPDX-License-Identifier: Apache-2.0
"""Evaluate exact Boolean/ANF/SAT complexity of Direct Modular Head R_13 (and R_12) vs #44 BM_HEAD (83.75 T)."""
import numpy as np, time, random
from pathlib import Path
from prefix import anf
from pysat.solvers import Solver
from minand_struct import encode, extract, evaluate

# Compute C_14(v) = 2^13 - Q0(v)*(257 + 2v) in [-d, d), Q0 odd!
vs = np.arange(128, dtype=np.int64)
B = [(vs >> i) & 1 for i in range(7)]

for name, t in [('R13 (t=14, U[14..19] in 0..63)', 14), ('R12 (t=13, U[13..19] in 0..127)', 13)]:
    Umax = (1 << (20 - t)) - 1
    N0 = 1 << (27 - t)
    C = np.zeros(128, dtype=np.int64)
    Q0 = np.zeros(128, dtype=np.int64)
    active = np.zeros(128, dtype=np.int64)
    for vi in range(128):
        di = 257 + 2 * vi
        q = N0 // di
        if q % 2 == 0: q += 1
        c0 = N0 - q * di
        assert -di <= c0 < di
        C[vi] = c0
        Q0[vi] = q
        active[vi] = 1 if (c0 + Umax >= di) else 0
    print(f'=== {name} ===')
    print(f'  active_v ({int(active.sum())}/128): vs={np.flatnonzero(active).tolist()}')
    print(f'  active ANF deg = {max(map(len, anf(B, active, 7)))}')
    # Check ANF degree of each bit of C (10-bit 2s complement: C & 0x3ff) and Q0 bits:
    degs_C = []
    for b in range(10):
        cb = (C >> b) & 1
        a = anf(B, cb, 7)
        degs_C.append(max(map(len, a)) if a else 0)
    print(f'  C[0..9] ANF degrees = {degs_C}')
    degs_Q = []
    nbq = (int(Q0.max())).bit_length()
    for b in range(nbq):
        qb = (Q0 >> b) & 1
        a = anf(B, qb, 7)
        degs_Q.append(max(map(len, a)) if a else 0)
    print(f'  Q0[0..{nbq-1}] ANF degrees = {degs_Q}')
    # Check Q0(v) transitions (step function of v!)
    trans = [vi for vi in range(1, 128) if Q0[vi] != Q0[vi - 1]]
    print(f'  Q0 transitions ({len(trans)}): {[(vi, int(Q0[vi-1]), int(Q0[vi])) for vi in trans[:12]]}')
    # Check active(v) thresholds (d - C[v]) for active v's:
    if t == 14:
        for vi in np.flatnonzero(active):
            di = 257 + 2 * int(vi)
            print(f'    v={vi:3d} (d={di}): C={int(C[vi]):4d}, thresh = d-C = {di - int(C[vi]):2d} (wrap when U[14..19] >= {di - int(C[vi])})')

# Quick SAT check on Q0[1..3] (the 3 bits of m = (Q0-17)//2 for t=14!):
N0 = 1 << 13
Q0_14 = np.array([(N0 // (257 + 2 * vi)) | 1 for vi in range(128)], dtype=np.int64)
# Wait: check N0 - Q0*d in [-d, d):
for vi in range(128):
    di = 257 + 2 * vi
    q = N0 // di
    if q % 2 == 0: q += 1
    Q0_14[vi] = q
m_bits = [((Q0_14 - 17) >> (1 + j)) & 1 for j in range(3)]
pats_m = {tuple(int(B[j][vi]) for j in range(7)): tuple(int(m_bits[o][vi]) for o in range(3)) for vi in range(128)}
print('\n=== SAT multi-output Q0_14 (3 bits m0,m1,m2 from v[0..6]) ===')
for k in (5, 6, 7):
    t0 = time.time()
    base, coef, rc = encode(pats_m, 7, 3, k, ret_rows=True)
    keys = list(pats_m); random.Random(1).shuffle(keys)
    with Solver(name='cadical195', bootstrap_with=base) as s:
        used = set()
        for p in keys[:32]: s.append_formula(rc(p, pats_m[p])); used.add(p)
        rem = 60000; st = 'TIMEOUT'
        while rem > 0:
            s.conf_budget(rem); r = s.solve_limited()
            if r is None: st = 'TIMEOUT'; break
            if not r: st = 'UNSAT'; break
            cand = extract({l for l in s.get_model() if l > 0}, coef, 7, 3, k)
            bad = [p for p in keys if p not in used and evaluate(cand, 7, p) != pats_m[p]]
            if not bad: st = 'SAT'; break
            for p in bad[:12]: s.append_formula(rc(p, pats_m[p])); used.add(p)
            rem = max(1, 60000 - s.accum_stats().get('conflicts', 0))
    print(f'  Q0_14 (3-out) k={k}: {st} ({time.time()-t0:.2f}s)', flush=True)
    if st == 'SAT': break
