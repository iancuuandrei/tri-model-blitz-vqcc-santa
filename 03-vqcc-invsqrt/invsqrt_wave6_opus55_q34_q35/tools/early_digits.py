# SPDX-License-Identifier: Apache-2.0
"""Exact all-x test: which top quotient digits of the astra-family BM are functions of (v, a later digit)."""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'base_astra'))
from numeric import load, main
from h1 import correction
from scale import CODE

k, q, P, target, tol = load()
x = np.arange(1, len(k) + 1)
P = P.copy()
P ^= np.array(CODE)[np.maximum(0, k - 7)]
u = 2 * P + correction()[(P >> 7) + 2048]
y, r = main(q, u)
v = q - 128
print('y range', y.min(), y.max(), 'bits', int(y.max()).bit_length(), 'top bit const', np.all((y >> 25) == 1))
def is_function(keys, target):
    # keys: int64 array of key codes; target: 0/1 array. Returns (#conflicting keys, #keys seen)
    order = np.argsort(keys, kind='stable')
    ks, ts = keys[order], target[order]
    starts = np.r_[0, np.flatnonzero(np.diff(ks)) + 1]
    mins = np.minimum.reduceat(ts, starts); maxs = np.maximum.reduceat(ts, starts)
    return int(np.sum(mins != maxs)), len(starts)
for j in range(24, 14, -1):
    t = (y >> j) & 1
    res = []
    for later in range(j - 1, max(j - 6, 0), -1):
        key = v * 2 + ((y >> later) & 1)
        c, n = is_function(key, t)
        res.append(f'y{later}:{c}/{n}')
    c0, n0 = is_function(v.astype(np.int64), t)
    print(f'y{j}: f(v) conflicts {c0}/{n0}; f(v, y_l): ' + ' '.join(res))
# joint: are y21, y20 functions of (v, y19)? also (v, y19, y18)
for j in (22, 21, 20, 19, 18):
    for l in (2, 3):
        key = v.astype(np.int64)
        for t2 in range(j - 1, j - 1 - l, -1):
            key = key * 2 + ((y >> t2) & 1)
        c, n = is_function(key, (y >> j) & 1)
        print(f'y{j} as f(v, y{j-1}..y{j-l}): conflicts {c} of {n} keys')
