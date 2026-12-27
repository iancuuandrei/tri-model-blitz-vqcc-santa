# SPDX-License-Identifier: Apache-2.0
"""Greedy degree-2 decompositions of partial Boolean functions: f = affine xor sum of products of two
affine forms. Each product is one CCX straight into the target (no temporary wires), so the result
is schedulable anywhere. Exhaustive search over the product terms at every step (numpy bit packs)."""

import numpy as np


def _pack(cols):
    """cols: (P,) or (K, P) uint8 -> packed uint64 words (K, W)."""
    cols = np.atleast_2d(cols)
    K, P = cols.shape
    W = (P + 63) // 64
    pad = np.zeros((K, W * 64), np.uint8)
    pad[:, :P] = cols
    bits = pad.reshape(K, W, 64).astype(np.uint64)
    return (bits << np.arange(64, dtype=np.uint64)).sum(axis=2, dtype=np.uint64)


def _popcount(a):
    a = a.copy()
    c = np.zeros(a.shape[:-1], np.int64)
    for w in range(a.shape[-1]):
        x = a[..., w]
        # SWAR popcount
        x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
        x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
        x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
        c += ((x * np.uint64(0x0101010101010101)) >> np.uint64(56)).astype(np.int64)
    return c


def decompose(pats, n, max_terms=16, seed=0):
    pts = list(pats)
    X = np.array(pts, dtype=np.uint8)                    # P x n
    y = np.array([pats[p][0] for p in pts], dtype=np.uint8)
    P = len(pts)
    # all linear forms (2^n) and their values
    masks = np.arange(1 << n)
    L = ((X[None, :, :] * ((masks[:, None] >> np.arange(n)[None, :]) & 1)[:, None, :].astype(np.uint8)).sum(axis=2) & 1).astype(np.uint8)
    Lp = _pack(L)                                        # 2^n x W
    ones = _pack(np.ones(P, np.uint8))[0]
    affine = np.concatenate([Lp, Lp ^ ones[None, :]])    # 2^(n+1) affine forms
    # candidate products: pairs of non-constant linear forms (constants fold into affine part)
    idx = [(a, b) for a in range(1, 1 << n) for b in range(a + 1, 1 << n)]
    A = np.array([i for i, _ in idx]); Bv = np.array([j for _, j in idx])
    prods = Lp[A] & Lp[Bv]                               # M x W
    r = _pack(y)[0]

    def dist_affine(v):
        return int(_popcount(affine ^ v[None, :]).min())

    terms = []
    cur = dist_affine(r)
    while cur > 0 and len(terms) < max_terms:
        # for every product, distance of r ^ p to the affine space: min over affine forms
        best = (cur, None)
        R = prods ^ r[None, :]                           # M x W
        # chunk over affine forms to bound memory
        dmin = np.full(len(prods), 10 ** 9, np.int64)
        for s in range(0, len(affine), 64):
            blk = affine[s:s + 64]
            d = _popcount(R[:, None, :] ^ blk[None, :, :])  # M x 64
            dmin = np.minimum(dmin, d.min(axis=1))
        j = int(dmin.argmin())
        if dmin[j] >= cur:
            # no single product improves: take the best anyway (escape) once
            if terms and terms[-1] == (int(A[j]), int(Bv[j])):
                break
        terms.append((int(A[j]), int(Bv[j])))
        r = r ^ prods[j]
        cur = int(dmin[j])
    if cur:
        return None
    # the affine remainder
    d = _popcount(affine ^ r[None, :])
    a = int(d.argmin())
    const = a >= (1 << n)
    lin = a % (1 << n)
    gates = []
    out = [-1] if const else []
    out += [i for i in range(n) if (lin >> i) & 1]
    for t, (p, q) in enumerate(terms):
        gates.append(dict(left=[i for i in range(n) if (p >> i) & 1], right=[i for i in range(n) if (q >> i) & 1]))
        out.append(n + t)
    return dict(gates=gates, outputs=[sorted(out)])
