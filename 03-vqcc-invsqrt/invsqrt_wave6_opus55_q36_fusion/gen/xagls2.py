# SPDX-License-Identifier: Apache-2.0
"""Simulated annealing over block-structured XOR-AND programs (pairs of ANDs, the second reading the
first; a final block of up to three). For every candidate the output affine combination is chosen
exactly by enumerating the span of (1, inputs, gates) on the care set. Numpy vectorized."""

import numpy as np


def blocks_of(k):
    out, g = [], 0
    while k - g > 3:
        out.append([g, g + 1])
        g += 2
    out.append(list(range(g, k)))
    return out


def search(pats, n, k, iters=4000, seed=0, T0=3.0):
    rng = np.random.default_rng(seed)
    pts = list(pats)
    X = np.array(pts, dtype=np.uint8)            # P x n
    y = np.array([pats[p][0] for p in pts], dtype=np.uint8)
    P = len(pts)
    allowed = {}
    for blk in blocks_of(k):
        for pos, g in enumerate(blk):
            allowed[g] = blk[:pos]
    m = 1 + n + k
    combos = ((np.arange(1 << m)[:, None] >> np.arange(m)[None, :]) & 1).astype(np.uint8)   # 2^m x m

    def gates_vals(forms):
        vals = []
        for g, (L, R) in enumerate(forms):
            a = (X @ L[0]) & 1
            b = (X @ R[0]) & 1
            for r in L[1]:
                a = a ^ vals[r]
            for r in R[1]:
                b = b ^ vals[r]
            vals.append((a & b).astype(np.uint8))
        return vals

    def err(forms):
        vals = gates_vals(forms)
        cols = np.stack([np.ones(P, np.uint8)] + [X[:, i] for i in range(n)] + vals, axis=1)   # P x m
        pred = (combos @ cols.T) & 1                                       # 2^m x P
        d = (pred != y[None, :]).sum(axis=1)
        j = int(d.argmin())
        return int(d[j]), j

    def rand_form(g):
        while True:
            mvec = rng.integers(0, 2, n).astype(np.uint8)
            refs = [r for r in allowed[g] if rng.random() < 0.5]
            if mvec.any() or refs:
                return (mvec, refs)

    forms = [(rand_form(g), rand_form(g)) for g in range(k)]
    cur, _ = err(forms)
    T = T0
    best = (cur, forms)
    for it in range(iters):
        g = int(rng.integers(k))
        side = int(rng.integers(2))
        L, R = forms[g]
        f = L if side == 0 else R
        mvec, refs = f[0].copy(), list(f[1])
        if allowed[g] and rng.random() < 0.25:
            r = allowed[g][int(rng.integers(len(allowed[g])))]
            refs = [x for x in refs if x != r] if r in refs else refs + [r]
        else:
            mvec[int(rng.integers(n))] ^= 1
            if rng.random() < 0.3:
                mvec[int(rng.integers(n))] ^= 1
        if not mvec.any() and not refs:
            continue
        nf = (mvec, refs)
        new = list(forms)
        new[g] = (nf, R) if side == 0 else (L, nf)
        e, _ = err(new)
        if e <= cur or rng.random() < np.exp((cur - e) / T):
            forms, cur = new, e
            if cur < best[0]:
                best = (cur, forms)
        T = max(0.1, T * 0.999)
        if cur == 0:
            break
    if best[0]:
        return None, best[0]
    forms = best[1]
    _, j = err(forms)
    gates = []
    for g, (L, R) in enumerate(forms):
        gates.append(dict(left=[i for i in range(n) if L[0][i]] + [n + r for r in L[1]],
                          right=[i for i in range(n) if R[0][i]] + [n + r for r in R[1]]))
    out = [(-1 if t == 0 else t - 1) for t in range(m) if (j >> t) & 1]
    return dict(gates=gates, outputs=[sorted(out)]), 0
