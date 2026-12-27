# SPDX-License-Identifier: Apache-2.0
"""Perturb the continued root by a flag riding on a loaded fractional wire (free park and un-park).
Run from work/src."""
import sys
import numpy as np
sys.path.insert(0, '.')
from numeric import M, main, reference
from folded import correction
from router import observable
from angles import fit
from norm_root import SMALL_N

F1 = M.F1
_wrap = M._wrap

def div1p(Q, delta, pert, rows=17):
    """M.div1 with pert = {position: flag array} XORed into the load of that fractional wire."""
    U = _wrap(delta.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def digit(pos, j):
        if pos == 13 - j:
            return 1
        i = pos - 6 + j
        if 0 <= i <= 6:
            return (Q >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j:
            return b[i]
        return 0
    g = lambda p: pert.get(p, 0)
    for j in range(1, rows + 1):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (digit(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = digit(p - 1, j)
        elif j == 6:
            cin = s[6]
        elif j <= 16:
            cin = np.where(s[j] == s[6], digit(-7, j), digit(-6, j))
        else:
            cin = digit(-6, j)
        ext = 0
        if j == 5:
            ext = ((1 ^ s[4] ^ s[3] ^ g(-1)) << (F1 - 1)) + ((1 ^ g(-2)) << (F1 - 2))
        elif j == 6:
            ext = (1 ^ s[5] ^ s[4] ^ g(-3)) << (F1 - 3)
        elif j == 7:
            ext = ((s[6] ^ s[4] ^ g(-4)) << (F1 - 4)) + (s[6] ^ s[5] ^ g(-5))
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = _wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    return s, U

x = np.arange(1, 256, dtype=np.int64)
k, _, q, dr = M.norm_root(x)
kr = k.copy(); qi = q.copy(); di = dr.copy()
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
for j in range(1, 4):
    kr[x == j] = 8; qi[x == j] = q3[j - 1]; di[x == j] = dr3[j - 1]
h = correction()
target, tol = reference(x)
cfg = fit(); delta = np.array(cfg['delta'], dtype=np.int64); MARGIN = cfg['margin']

def run(s):
    D = M.div2_dividend(s, np.zeros_like(kr))
    z, _ = M.div2(qi, D); _, P = M.quotient(z)
    u = 2 * P + h[(P >> 7) + 2048]
    ok = (u >= -524288) & (u < 524288) & ((u ^ P) >= 0)
    y, r = main(qi, u)
    return D, P, u, y, r, ok

def errs(y):
    w = observable(y, kr)
    out = []
    for o in range(8):
        ph = (w.astype(np.uint64) << 28) + (np.uint64(o) << np.uint64(61))
        for j in range(33):
            ph += (((w >> j) & 1) * delta[j]).astype(np.uint64)
        out.append((ph - target).view(np.int64))
    return np.array(out)


def finish(D):
    z, _ = M.div2(qi, D); _, P = M.quotient(z)
    u = 2 * P + h[(P >> 7) + 2048]
    ok = (u >= -524288) & (u < 524288) & ((u ^ P) >= 0)
    y, r = main(qi, u)
    return y, r, ok
