# SPDX-License-Identifier: Apache-2.0
"""Wave-7 Stage 2: first-principles exact analysis of an m = 6 invsqrt architecture (own code, numpy).

Chain (every legal x, n_p = 10):
  NORM    n = x 4^k in [2^20, 2^22)
  ROOT    Q = isqrt(n >> 8) in [64, 127]  (6 variable bits v = Q - 64),  d = 2Q + 1 in [129, 255]
  CENTRE  c = 8d (= 16Q + 8),  delta = n - c^2 = n - 64 d^2,  eps = delta / c^2
  root    sqrt(n) = c + t = c (1 + u),  u = t / c in [-1/d, 1/d)
  target  2^k / sqrt(n) = 2^(k-3) / (d (1 + u)) = 2^(k-36) * (2^6 N / d),  N = 2^27 / (1 + u)

Two ways to obtain the first-order term (both end in MAIN: Y = 2^6 N / d):
  CR (continued root, the record's family):  DIV1 continues the root (digits of t), DIV2 P = -2^26 u = -2^23 t / d,
       N = 2^27 + 2P + C_cr,  C_cr = 2^27 u^2 / (1 + u)
  DD (direct delta/d, the V155 / newgen family): DIV1 q1 ~ delta / d, DIV2 P = -2^26 eps = -2^20 delta / d^2,
       N = 2^27 + P + C_dd,   C_dd = 2^27 ((1 + eps)^(-1/2) - 1 + eps / 2)

Usage:  python m6.py bounds | head [W...] | pairs
"""
import math
import sys

import numpy as np

MAX_X = 3133452


def norm(x):
    x = np.asarray(x, dtype=np.int64)
    n = x.copy()
    k = np.zeros_like(x)
    for _ in range(11):
        f = n < (1 << 20)
        n = np.where(f, n << 2, n)
        k += f
    assert ((n >= 1 << 20) & (n < 1 << 22)).all()
    return n, k


def isqrt_np(a):
    r = np.floor(np.sqrt(a.astype(np.float64))).astype(np.int64)
    r = np.where(r * r > a, r - 1, r)
    r = np.where((r + 1) * (r + 1) <= a, r + 1, r)
    return r


def chain(x=None):
    if x is None:
        x = np.arange(1, MAX_X + 1, dtype=np.int64)
    n, k = norm(x)
    Q = isqrt_np(n >> 8)
    assert ((Q >= 64) & (Q <= 127)).all()
    d = 2 * Q + 1
    delta = n - 64 * d * d
    return dict(x=x, n=n, k=k, Q=Q, v=Q - 64, d=d, delta=delta)


def ideal_N(n, d, scale_bits=27):
    """N = round(2^scale / (1+u)) = round(2^(scale+3) d / sqrt(n)), exact integer arithmetic on unique (n, d).
    Cached for the full domain in analysis/idealN_<scale>.npy."""
    import os
    cache = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'analysis', f'idealN_{scale_bits}.npy')
    if len(n) == MAX_X and os.path.exists(cache):
        return np.load(cache)
    out = _ideal_N(n, d, scale_bits)
    if len(n) == MAX_X:
        np.save(cache, out)
    return out


def _ideal_N(n, d, scale_bits):
    key = n * 256 + (d - 129)
    uk, inv = np.unique(key, return_inverse=True)
    out = np.empty(len(uk), np.int64)
    for i, kk in enumerate(uk.tolist()):
        nn, dd = kk >> 8, (kk & 255) + 129
        # round(sqrt(2^(2s+6) d^2 / n)) = floor((isqrt(4 * 2^(2s+6) d^2 // n) + 1) / 2)
        r = math.isqrt((4 << (2 * scale_bits + 6)) * dd * dd // nn)
        out[i] = (r + 1) >> 1
    return out[inv]


def bounds():
    C = chain()
    n, d, delta = C['n'], C['d'], C['delta']
    sq = np.sqrt(n.astype(np.float64))
    t = sq - 8 * d
    u = t / (8 * d)
    eps = delta / (64.0 * d * d)
    print(f'inputs {len(n):,}; distinct n {len(np.unique(n)):,}; d in [{d.min()}, {d.max()}] ({len(np.unique(d))} values)')
    print(f'delta = n - 64 d^2 in [{delta.min()}, {delta.max()}]  ({int(max(-delta.min(), delta.max())).bit_length() + 1} bits signed)')
    print(f't = sqrt(n) - 8d in [{t.min():.6f}, {t.max():.6f}]')
    print(f'u = t/(8d) in [{u.min():.6e}, {u.max():.6e}]   (1/129 = {1/129:.6e}); max|u| = 2^{math.log2(np.abs(u).max()):.4f}')
    print(f'eps = delta/(64 d^2) in [{eps.min():.6e}, {eps.max():.6e}]; delta/(16 d^2) = 4 eps in [{4*eps.min():.6e}, {4*eps.max():.6e}]')
    Pcr = -(2 ** 26) * u
    Ccr = (2 ** 27) * u * u / (1 + u)
    Pdd = -(2 ** 26) * eps
    Cdd = (2 ** 27) * ((1 + eps) ** -0.5 - 1 + eps / 2)
    for nm, P, Cc in (('CR', Pcr, Ccr), ('DD', Pdd, Cdd)):
        print(f'{nm}: P in [{P.min():.1f}, {P.max():.1f}] ({int(np.abs(P).max()).bit_length() + 1} bits signed); '
              f'C in [{Cc.min():.3f}, {Cc.max():.3f}] ({int(Cc.max()).bit_length()} bits)')
    # m=7 comparison (record family): d = 257..511, u in [-1/d, 1/d)
    d7 = np.arange(257, 512, 2)
    print(f'm=7 reference: max|u| <= 1/257 -> C_cr <= {2**27 * (1/257)**2 / (1 - 1/257):.1f}; m=6: <= {2**27 * (1/129)**2 / (1 - 1/129):.1f}')
    return C


def head(Ws=(22, 23, 24, 25), trange=(20, 11)):
    """MAIN head theorem at m=6 on the ideal dividend N = round(2^27/(1+u)) (and floor/ceil variants).
    R_t = (N mod d 2^(t+1)) - d 2^t; control of row t-1 is sign(R_t). With W field wires holding R_t mod 2^W,
    is sign(R_t) a function of (v, top b bits of R_t mod 2^W)?  Report the least b, or the collision count."""
    C = chain()
    n, d, v = C['n'], C['d'], C['v']
    N = ideal_N(n, d)
    print(f'N - 2^27 in [{(N - (1 << 27)).min()}, {(N - (1 << 27)).max()}]')
    res = {}
    for t in range(trange[0], trange[1] - 1, -1):
        R = (N % (d << (t + 1))) - (d << t)
        s = (R < 0).astype(np.int64)
        line = [f't={t:2d} (row {t-1} control) |R|<d2^{t}, fits in {t + 9} bits; P(s=1)={s.mean():.4f}']
        for W in Ws:
            Rm = R & ((1 << W) - 1)
            best = None
            for b in range(0, min(W, 14) + 1):
                key = v * (1 << b) + (Rm >> (W - b))
                coll, keys, xs = collisions(key, s)
                if coll == 0:
                    best = (b, keys)
                    break
            if best is None:
                key = v.astype(np.int64) * (1 << W) + Rm
                coll, keys, xs = collisions(key, s)
                line.append(f'W{W}: NONE ({coll} colliding keys, {xs} x, at b=W)')
                res[(t, W)] = ('none', coll, xs)
            else:
                line.append(f'W{W}: b={best[0]}')
                res[(t, W)] = ('b', best[0], best[1])
        print('  '.join(line), flush=True)
    return res


def collisions(key, s):
    """(#keys with both s values, #keys, #inputs in those keys).  Compacts keys first (np.unique) so that wide
    keys (v * 2^W + R) cost no huge bincount."""
    uk, inv = np.unique(key, return_inverse=True)
    n1 = np.bincount(inv, weights=s, minlength=len(uk))
    nn = np.bincount(inv, minlength=len(uk))
    bad = (n1 > 0) & (n1 < nn)
    return int(bad.sum()), int(len(uk)), int(nn[bad].sum())


def pairs(guard=(0, 1, 2)):
    """Partial-product pairs of the quadratic HO term that weigh at least 2^-g N-LSB.
    C ~ a P^2 / 2^25 with P on bits 0..B-1 (|P| < 2^B): pair (i<=j) weighs a 2^(i+j-25) (x2 for i<j)."""
    out = {}
    for nm, B, a in (('m7 CR (record)', 18, 1.0), ('m6 CR', 19, 1.0), ('m6 DD', 20, 0.375)):
        row = []
        for g in guard:
            cnt = 0
            for i in range(B):
                for j in range(i, B):
                    w = a * (2.0 ** (i + j - 25)) * (2 if i < j else 1)
                    if w >= 2.0 ** -g:
                        cnt += 1
            row.append(cnt)
        out[nm] = row
        print(f'{nm}: |P|<2^{B}, coefficient {a}: pairs >= 1, 1/2, 1/4 LSB: {row}')
    return out


if __name__ == '__main__':
    cmd = sys.argv[1] if len(sys.argv) > 1 else 'bounds'
    if cmd == 'bounds':
        bounds()
    elif cmd == 'head':
        Ws = tuple(int(w) for w in sys.argv[2:]) or (22, 23, 24, 25)
        head(Ws)
    elif cmd == 'pairs':
        pairs()
