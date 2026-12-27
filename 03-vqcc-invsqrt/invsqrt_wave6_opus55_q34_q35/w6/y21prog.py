# SPDX-License-Identifier: Apache-2.0
"""Search small XOR-AND programs for ~y21 = f(v6..v1, ~y20) that run with one clean temporary (target used as
accumulator storage), so the digit can be rebuilt at 35 wires. Exact on all legal x (care set from bm_word.npz)."""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra'))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra', 'vendor'))
from invsqrt_fk_minand_sb import solve_cegar, evaluate
import invsqrt_fw_chiprog as CP
D = np.load(os.path.join(HERE, '..', 'analysis', 'bm_word.npz'))
y, v = D['y'], D['v'].astype(np.int64)
# inputs in w22 order: v6, v5, v4, v3, v2, v1, ~y20 (as stored, but before the program the caller flips it: x(nxt))
# bm.restore: x(reg[22]) -> input = y20 ; output XORed into zero target then x(target) -> target = ~f -> f = y21
ins = [(v >> i) & 1 for i in (6, 5, 4, 3, 2, 1)] + [(y >> 20) & 1]
tgt = (y >> 21) & 1
code = np.zeros(len(v), np.int64)
for col in ins + [tgt]:
    code = code * 2 + col
pats = {}
for cc in np.unique(code).tolist():
    bits = [(cc >> (7 - i)) & 1 for i in range(8)]
    assert pats.setdefault(tuple(bits[:7]), (bits[7],)) == (bits[7],)
print('care patterns', len(pats), flush=True)
found = []
for k in (int(a) for a in (sys.argv[1:] or ['6', '7'])):
    for seed in range(1, 41):
        t0 = time.time()
        prog, _ = solve_cegar(pats, 7, 1, k, 'cadical195', seed=seed)
        if prog is None:
            print('k', k, 'unsat'); break
        b1 = CP.schedule_acc(prog, 7, 1)
        b2 = CP.schedule_acc(prog, 7, 2)
        print(f'k={k} seed={seed} acc1={b1 is not None} acc2={b2 is not None} ({time.time()-t0:.1f}s)', flush=True)
        if b1 is not None:
            found.append(dict(k=k, seed=seed, prog=prog, budget=1, cost=b1[0]))
            break
    if found:
        break
json.dump(found, open(os.path.join(HERE, '..', 'analysis', 'y21_budget1.json'), 'w'), indent=1)
print('found', [(f['k'], f['seed'], f['cost']) for f in found])
