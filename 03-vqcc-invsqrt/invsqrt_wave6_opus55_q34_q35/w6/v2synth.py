# SPDX-License-Identifier: Apache-2.0
"""One exact SAT call (vendor min-AND encoding, CaDiCaL): is there a K-AND XOR-AND program for
v2 = f(v1, y18..y24) on its 191 care patterns (all legal x)?  python v2synth.py K"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'base_astra', 'vendor'))
from invsqrt_fk_minand_sb import encode, extract, evaluate
from pysat.solvers import Solver
K = int(sys.argv[1])
D = np.load(os.path.join(HERE, '..', 'analysis', 'bm_word.npz'))
y, v = D['y'], D['v'].astype(np.int64)
ins = [(v >> 1) & 1] + [(y >> j) & 1 for j in range(18, 25)]     # names: q16, w19..w25
tgt = (v >> 2) & 1
code = np.zeros(len(v), np.int64)
for col in ins + [tgt]:
    code = code * 2 + col
pats = {}
for cc in np.unique(code).tolist():
    bits = [(cc >> (8 - i)) & 1 for i in range(9)]
    assert pats.setdefault(tuple(bits[:8]), (bits[8],)) == (bits[8],)
t0 = time.time()
cls, coef = encode(pats, 8, 1, K)
with Solver(name='cadical195', bootstrap_with=cls) as s:
    ok = s.solve()
    res = None
    if ok:
        mdl = set(l for l in s.get_model() if l > 0)
        res = extract(mdl, coef, 8, 1, K)
        assert all(evaluate(res, 8, p) == pats[p] for p in pats)
        res['inputs'] = ['q16'] + [f'w{j + 1}' for j in range(18, 25)]
print(f'K={K} care={len(pats)} sat={ok} time={time.time() - t0:.1f}s', flush=True)
json.dump(dict(K=K, sat=ok, prog=res, seconds=time.time() - t0),
          open(os.path.join(HERE, '..', 'analysis', f'v2synth_K{K}.json'), 'w'), indent=1)
