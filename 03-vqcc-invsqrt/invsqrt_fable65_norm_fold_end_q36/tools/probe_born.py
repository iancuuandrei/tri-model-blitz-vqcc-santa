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

g8 = (kr >= 8).astype(np.int64); i9 = (kr == 9).astype(np.int64)
for name, pert in [('none', {}), ('g@-3', {-3: g8}), ('g@-4', {-4: g8}), ('g@-5', {-5: g8}),
                   ('i@-3', {-3: i9}), ('i@-2', {-2: i9}), ('i@-1', {-1: i9}), ('g@-2', {-2: g8}),
                   ('g@-3,i@-2', {-3: g8, -2: i9}), ('g@-3,i@-1', {-3: g8, -1: i9}),
                   ('k8@-3,i@-2', {-3: g8 ^ i9, -2: i9}), ('i@-3,g@-2', {-3: i9, -2: g8})]:
    s, _ = div1p(qi, di, pert)
    D, P, u, y, r, ok = run(s)
    E = np.abs(errs(y)); best = E.min(axis=0); off = E.argmin(axis=0)
    ratio = best / tol.astype(np.float64)
    need = (tol.astype(np.int64) - best) >= MARGIN
    bad = np.flatnonzero((kr >= 8) & (x >= 4) & ~(need & ok))
    print(f'{name:12s} bad={len(bad):2d} {[(int(x[b]), round(float(ratio[b]),2)) for b in bad[:14]]}  max_ok_ratio={ratio[(kr>=8)&(x>=4)].max():.3f}', flush=True)
    if name in ('none', 'g@-3'):
        print('   offsets by x (k>=8, x>=4):', {int(a): int(o) for a, o in zip(x[(kr>=8)&(x>=4)], off[(kr>=8)&(x>=4)])})

print('--- combined: i rides -3, then D[0] ^= g at the DIV1/DIV2 boundary')
from prefix import solve
def pack(v):
    return int.from_bytes(np.packbits(np.asarray(v, dtype=np.uint8), bitorder='little'), 'little')
def bits(v, n):
    return [((v >> i) & 1).astype(np.uint8) for i in range(n)]
def affine(cols, tgt, rows):
    cs = [pack(np.ones(len(rows), dtype=np.uint8))] + [pack(c[rows]) for c in cols]
    return solve(cs, pack(tgt[rows]))
for name, pert, m8, m9 in [('i@-3,D^=g', {-3: i9}, 1, 1), ('i@-3,D^=g(k8 only)', {-3: i9}, 1, 0),
                           ('i@-3,D^=2g', {-3: i9}, 2, 2), ('i@-3,D^=3g', {-3: i9}, 3, 3)]:
    s, _ = div1p(qi, di, pert)
    D = M.div2_dividend(s, np.zeros_like(kr)) ^ np.where(kr == 8, m8, 0) ^ np.where(kr == 9, m9, 0)
    z, _ = M.div2(qi, D); _, P = M.quotient(z)
    u = 2 * P + h[(P >> 7) + 2048]
    ok = (u >= -524288) & (u < 524288) & ((u ^ P) >= 0)
    y, r = main(qi, u)
    E = np.abs(errs(y)); best = E.min(axis=0); off = E.argmin(axis=0)
    ratio = best / tol.astype(np.float64)
    need = (tol.astype(np.int64) - best) >= MARGIN
    sel = (kr >= 8)
    bad = np.flatnonzero(sel & ~(need & ok))
    pre = bits(D & ((1 << 18) - 1), 18) + bits(qi - 128, 7)
    post = bits(y, 25) + bits(qi - 128, 7) + bits(r, 3)
    rows = np.flatnonzero(kr >= 7); rows8 = np.flatnonzero(kr >= 8)
    keyp = sum(c.astype(np.int64) << n for n, c in enumerate(pre))
    keyq = sum(c.astype(np.int64) << n for n, c in enumerate(post))
    print(f'{name:22s} bad={len(bad)} {[(int(x[b]), round(float(ratio[b]),2)) for b in bad[:10]]} maxratio={ratio[sel].max():.3f}',
          'offsets!=0:', {int(a): int(o) for a, o in zip(x[sel], off[sel]) if o},
          'pre_distinct', len(set(keyp[rows].tolist())) == len(rows), 'post_distinct', len(set(keyq[rows].tolist())) == len(rows),
          'pre_g_aff', affine(pre, g8.astype(np.uint8), rows) is not None,
          'post_g_aff', affine(post, g8.astype(np.uint8), rows) is not None,
          'post_i_aff', affine(post, i9.astype(np.uint8), rows8) is not None, flush=True)
