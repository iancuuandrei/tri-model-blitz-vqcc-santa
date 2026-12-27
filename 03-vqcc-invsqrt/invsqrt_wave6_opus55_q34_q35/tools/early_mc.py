# SPDX-License-Identifier: Apache-2.0
"""Minimal AND count of the early BM digits y20..y24 as functions of (v, y19) on their exact all-x care set."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'base_astra'))
from numeric import load, main
from h1 import correction
from scale import CODE
from mcsat import minimize

k, q, P, target, tol = load()
P = P.copy(); P ^= np.array(CODE)[np.maximum(0, k - 7)]
u = 2 * P + correction()[(P >> 7) + 2048]
y, r = main(q, u)
v = (q - 128).astype(np.int64)
out = {}
for j in [int(a) for a in sys.argv[1:]] or [24, 23, 22, 21, 20]:
    key = v * 2 + ((y >> 19) & 1)
    t = (y >> j) & 1
    uk, idx = np.unique(key, return_index=True)
    rows = [tuple(int(b) for b in [(kk >> 1 >> i) & 1 for i in range(7)] + [kk & 1]) for kk in uk]
    vals = [int(t[i]) for i in idx]
    # consistency
    print(f'y{j}: care {len(rows)} of 256', flush=True)
    K, c = minimize(rows, vals, 8, kmax=14)
    print(f'y{j}: min ANDs = {K}', json.dumps(c), flush=True)
    out[f'y{j}'] = dict(K=K, circ=c, care=len(rows))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'early_mc_' + '_'.join(sys.argv[1:] or ['all']) + '.json'), 'w'), indent=1)
