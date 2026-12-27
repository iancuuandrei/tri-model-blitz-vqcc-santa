# SPDX-License-Identifier: Apache-2.0
"""Saturated-class (x<256) separators under alternative parking codes. Run from work/src."""
import sys, itertools
import numpy as np
sys.path.insert(0, '.')
from numeric import M, main, reference
from folded import correction
from router import observable
from angles import fit
from prefix import solve
from norm_root import SMALL_N

x = np.arange(1, 256, dtype=np.int64)
k, _, q, dr = M.norm_root(x)
kr = k.copy(); qi = q.copy(); di = dr.copy()
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
for j in range(1, 4):
    kr[x == j] = 8; qi[x == j] = q3[j - 1]; di[x == j] = dr3[j - 1]
s, _ = M.div1(qi, di)
D0 = M.div2_dividend(s, np.zeros_like(kr))
h = correction()
target, tol = reference(x)
cfg = fit()
delta = np.array(cfg['delta'], dtype=np.int64)
MARGIN = cfg['margin']

def run(D):
    z, _ = M.div2(qi, D); _, P = M.quotient(z)
    u = 2 * P + h[(P >> 7) + 2048]
    ok = (u >= -524288) & (u < 524288) & ((u ^ P) >= 0)
    y, r = main(qi, u)
    return P, u, y, r, ok

def phase_err(y, kk, off):
    w = observable(y, kk)
    ph = (w.astype(np.uint64) << 28) + (off.astype(np.uint64) << 61)
    for j in range(33):
        ph += (((w >> j) & 1) * delta[j]).astype(np.uint64)
    return (ph - target).view(np.int64)

def best_offset(y, kk):
    best = None
    for o in range(8):
        e = phase_err(y, kk, np.full(len(x), o))
        if best is None:
            best = (np.abs(e), np.full(len(x), o))
        else:
            better = np.abs(e) < best[0]
            best = (np.where(better, np.abs(e), best[0]), np.where(better, o, best[1]))
    return best

def pack(v):
    return int.from_bytes(np.packbits(np.asarray(v, dtype=np.uint8), bitorder='little'), 'little')

def affine(cols, tgt, rows):
    cs = [pack(np.ones(len(rows), dtype=np.uint8))] + [pack(c[rows]) for c in cols]
    return solve(cs, pack(tgt[rows]))

def bits(v, n):
    return [((v >> i) & 1).astype(np.uint8) for i in range(n)]

sat = kr >= 7
print('classes', [(j, int(np.sum(kr == j))) for j in (7, 8, 9)])
for m8, m9 in itertools.product(range(4), range(4)):
    D = D0 ^ np.where(kr == 8, m8, 0) ^ np.where(kr == 9, m9, 0)
    P, u, y, r, ok = run(D)
    err, off = best_offset(y, kr)
    ratio = err / tol.astype(np.float64)
    slack_ok = (tol.astype(np.int64) - err) >= MARGIN
    bad = np.flatnonzero(~(slack_ok & ok) & (kr >= 8))
    pre = bits(D & ((1 << 18) - 1), 18) + bits(qi - 128, 7)
    post = bits(y, 25) + bits(qi - 128, 7) + bits(r, 3)
    g = (kr >= 8).astype(np.uint8); i9 = (kr == 9).astype(np.uint8)
    rows = np.flatnonzero(sat); rows8 = np.flatnonzero(kr >= 8)
    keyp = sum(c.astype(np.int64) << n for n, c in enumerate(pre))
    keyq = sum(c.astype(np.int64) << n for n, c in enumerate(post))
    res = dict(
        pre_g=affine(pre, g, rows) is not None, pre_i=affine(pre, i9, rows8) is not None,
        post_g=affine(post, g, rows) is not None, post_i=affine(post, i9, rows8) is not None,
        pre_distinct=len(set(keyp[rows].tolist())) == len(rows),
        post_distinct=len(set(keyq[rows].tolist())) == len(rows))
    print(f'm8={m8} m9={m9} bad={len(bad)} {[int(x[b]) for b in bad[:12]]} maxratio8+={ratio[kr>=8].max():.3f}', res, flush=True)
