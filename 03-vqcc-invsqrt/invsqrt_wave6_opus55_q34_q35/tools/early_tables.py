# SPDX-License-Identifier: Apache-2.0
"""Dump exact care tables: y_j as a function of (v, y_{j-1}) and of (v, y19), astra-family BM, all x."""
import sys, os, json, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'base_astra'))
from numeric import load, main
from h1 import correction
from scale import CODE
k, q, P, target, tol = load()
P = P.copy(); P ^= np.array(CODE)[np.maximum(0, k - 7)]
u = 2 * P + correction()[(P >> 7) + 2048]
y, r = main(q, u)
v = (q - 128).astype(np.int64)
np.savez_compressed(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'bm_word.npz'), y=y, r=r, v=v, k=k, u=u)
out = {}
for j in range(24, 18, -1):
    for lname, l in (('chain', j - 1), ('y19', 19)):
        if l >= j:
            continue
        key = v * 2 + ((y >> l) & 1)
        t = (y >> j) & 1
        uk, idx = np.unique(key, return_index=True)
        tab = {int(kk): int(t[i]) for kk, i in zip(uk, idx)}
        # verify function
        if not np.all(np.array([tab[int(kk)] for kk in key]) == t):
            print(j, lname, "not a function"); continue
        out[f'y{j}|{lname}'] = tab
        print(j, lname, len(tab))
json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'analysis', 'early_tables.json'), 'w'))
