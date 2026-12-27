# SPDX-License-Identifier: Apache-2.0
"""Direct SAT enumeration of small programs for ~y21 = f(v6..v1, y20) (95 care patterns, all legal x) and a check of
which run with a given temporary budget (vendor scheduler, target used as storage)."""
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
ins = [(v >> i) & 1 for i in (6, 5, 4, 3, 2, 1)] + [(y >> 20) & 1]
tgt = (y >> 21) & 1
code = np.zeros(len(v), np.int64)
for col in ins + [tgt]:
    code = code * 2 + col
pats = {}
for cc in np.unique(code).tolist():
    bits = [(cc >> (7 - i)) & 1 for i in range(8)]
    pats[tuple(bits[:7])] = (bits[7],)
budget = int(sys.argv[1]) if len(sys.argv) > 1 else 1
kmax = int(sys.argv[2]) if len(sys.argv) > 2 else 8
best = []
for k in range(1, kmax + 1):
    cls, coef = encode(pats, 7, 1, k)
    t0 = time.time(); n_sol = 0
    with Solver(name='cadical195', bootstrap_with=cls) as s:
        while n_sol < 400 and s.solve():
            mdl = set(l for l in s.get_model() if l > 0)
            prog = extract(mdl, coef, 7, 1, k)
            assert all(evaluate(prog, 7, p) == pats[p] for p in pats)
            n_sol += 1
            sch = CP.schedule_acc(prog, 7, budget)
            if sch is not None:
                best.append(dict(k=k, prog=prog, cost=sch[0]))
                print(f'k={k}: budget-{budget} program found after {n_sol} solutions ({time.time()-t0:.1f}s) cost {sch[0]}', flush=True)
                break
            # block this exact structure assignment
            s.add_clause([-l for l in sorted(mdl) if any(l == vv for vv in coef.values())])
        else:
            print(f'k={k}: {n_sol} solutions, none with budget {budget} ({time.time()-t0:.1f}s)', flush=True)
    if best:
        break
json.dump(best, open(os.path.join(HERE, '..', 'analysis', f'y21_budget{budget}.json'), 'w'), indent=1)
