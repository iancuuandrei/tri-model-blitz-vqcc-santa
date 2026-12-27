# SPDX-License-Identifier: Apache-2.0
"""~y21 rebuild at 35 wires: y21 = A(v6..v1) XOR y20 AND B(v6..v1), with A and B 6-input programs that run with one
clean temporary. Exact on all legal x. Writes analysis/y21_split.json (programs in the vendor XOR-AND format)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra'))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra', 'vendor'))
from invsqrt_fk_minand_sb import encode, extract, evaluate
from pysat.solvers import Solver
import invsqrt_fw_chiprog as CP
D = np.load(os.path.join(HERE, '..', 'analysis', 'bm_word.npz'))
y, v = D['y'], D['v'].astype(np.int64)
vb = [(v >> i) & 1 for i in (6, 5, 4, 3, 2, 1)]
key = np.zeros(len(v), np.int64)
for col in vb:
    key = key * 2 + col
f = {}
for kk, b20, b21 in zip(key.tolist(), ((y >> 20) & 1).tolist(), ((y >> 21) & 1).tolist()):
    assert f.setdefault((kk, b20), b21) == b21
def bits(kk):
    return tuple((kk >> (5 - i)) & 1 for i in range(6))
def synth(pats, kmax=8, budget=1, name=''):
    for k in range(0, kmax + 1):
        cls, coef = encode(pats, 6, 1, k)
        t0 = time.time(); n = 0
        with Solver(name='cadical195', bootstrap_with=cls) as s:
            while n < 300 and s.solve():
                mdl = set(l for l in s.get_model() if l > 0)
                prog = extract(mdl, coef, 6, 1, k)
                n += 1
                sch = CP.schedule_acc(prog, 6, budget)
                if sch is not None:
                    print(f'{name}: k={k} budget-{budget} after {n} ({time.time()-t0:.1f}s)', flush=True)
                    return k, prog
                s.add_clause([-l for l in sorted(mdl) if any(l == vv for vv in coef.values())])
        print(f'{name}: k={k} none ({n} solutions, {time.time()-t0:.1f}s)', flush=True)
    return None, None
# B: boundary indicator where both y20 values occur
Bp = {}
for kk in range(64):
    if (kk, 0) in f and (kk, 1) in f:
        Bp[bits(kk)] = (f[(kk, 0)] ^ f[(kk, 1)],)
print('B care', len(Bp), 'ones', sum(x[0] for x in Bp.values()))
kB, progB = synth(Bp, name='B')
def ev(prog, kk):
    return evaluate(prog, 6, bits(kk))[0]
# A: given B's chosen values everywhere, A(v) = f(v, y20) ^ y20 B(v) wherever defined
Ap = {}
for (kk, b20), val in f.items():
    a = val ^ (b20 & ev(progB, kk))
    assert Ap.setdefault(bits(kk), (a,)) == (a,)
print('A care', len(Ap))
kA, progA = synth(Ap, name='A')
for kk in range(64):
    for b20 in (0, 1):
        if (kk, b20) in f:
            assert (ev(progA, kk) ^ (b20 & ev(progB, kk))) == f[(kk, b20)]
json.dump(dict(A=progA, B=progB, kA=kA, kB=kB, inputs=['v6', 'v5', 'v4', 'v3', 'v2', 'v1']),
          open(os.path.join(HERE, '..', 'analysis', 'y21_split.json'), 'w'), indent=1)
print('total ANDs per evaluation', kA, '+', kB, 'x2 (B computed and uncomputed) + 1 =', kA + 2 * kB + 1)
