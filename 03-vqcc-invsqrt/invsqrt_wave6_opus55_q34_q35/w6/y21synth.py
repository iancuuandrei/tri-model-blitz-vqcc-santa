# SPDX-License-Identifier: Apache-2.0
"""Exact SAT (vendor encoding) for ~y21 rebuild programs y21 = f(v6..v1, y20) with K ANDs; keep enumerating until
one runs with BUDGET clean temporaries (target as storage). python y21synth.py K BUDGET"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra', 'vendor'))
from invsqrt_fk_minand_sb import encode, extract, evaluate
from pysat.solvers import Solver
import invsqrt_fw_chiprog as CP
K, BUDGET = int(sys.argv[1]), int(sys.argv[2])
D = np.load(os.path.join(HERE, '..', 'analysis', 'bm_word.npz'))
y, v = D['y'], D['v'].astype(np.int64)
ins = [(v >> i) & 1 for i in (6, 5, 4, 3, 2, 1)] + [(y >> 20) & 1]
tgt = (y >> 21) & 1
code = np.zeros(len(v), np.int64)
for col in ins + [tgt]:
    code = code * 2 + col
pats = {}
for cc in np.unique(code).tolist():
    bits = [(cc >> (7 - i)) & 1 for i in range(8)]
    pats[tuple(bits[:7])] = (bits[7],)
t0 = time.time()
cls, coef = encode(pats, 7, 1, K)
found = None; n = 0
with Solver(name='cadical195', bootstrap_with=cls) as s:
    while s.solve():
        n += 1
        mdl = set(l for l in s.get_model() if l > 0)
        prog = extract(mdl, coef, 7, 1, K)
        sch = CP.schedule_acc(prog, 7, BUDGET)
        print(f'K={K} sol {n} budget{BUDGET}={sch is not None} t={time.time()-t0:.0f}s', flush=True)
        if sch is not None:
            found = prog; break
        s.add_clause([-l for l in sorted(mdl) if any(l == vv for vv in coef.values())])
        if n >= 200: break
print(f'K={K} done sat_solutions={n} found={found is not None} time={time.time()-t0:.0f}s', flush=True)
json.dump(dict(K=K, budget=BUDGET, prog=found, n=n), open(os.path.join(HERE, '..', 'analysis', f'y21synth_K{K}_b{BUDGET}.json'), 'w'), indent=1)
