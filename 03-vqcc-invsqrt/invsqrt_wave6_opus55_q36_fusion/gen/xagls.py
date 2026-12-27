# SPDX-License-Identifier: Apache-2.0
"""Local search for small XOR-AND programs on a partial truth table (a fast heuristic companion to
xagsat). The output form is solved exactly by GF(2) elimination for every candidate gate set, so the
search only moves the AND factors. Structure is restricted to independent blocks (pairs, final
triple), which a two-temporary schedule computes at exactly one Toffoli per AND."""

import numpy as np


def _solve_gf2(cols, y):
    """cols: list of uint64 bitmasks over points (one per column); y: bitmask. Returns column subset or None."""
    basis = {}
    for j, c in enumerate(cols):
        m = 1 << j
        while c:
            p = c.bit_length() - 1
            if p not in basis:
                basis[p] = (c, m)
                break
            bc, bm = basis[p]
            c ^= bc
            m ^= bm
    sel = 0
    while y:
        p = y.bit_length() - 1
        if p not in basis:
            return None
        bc, bm = basis[p]
        y ^= bc
        sel ^= bm
    return sel


def search(pats, n, k, iters=20000, seed=1, blocks=None):
    rng = np.random.default_rng(seed)
    pts = list(pats)
    X = np.array(pts, dtype=np.int64)            # P x n
    yv = np.array([pats[p][0] for p in pts], dtype=np.int64)
    P = len(pts)

    def tomask(arr):
        return int("".join("1" if b else "0" for b in arr[::-1]), 2) if len(arr) else 0

    ymask = tomask(yv)
    onemask = (1 << P) - 1
    if blocks is None:
        blocks = []
        g = 0
        while k - g > 3:
            blocks.append([g, g + 1])
            g += 2
        blocks.append(list(range(g, k)))
    allowed = {}
    for blk in blocks:
        for pos, g in enumerate(blk):
            allowed[g] = blk[:pos]

    def random_form(g):
        m = rng.integers(0, 2, n).astype(np.int64)
        refs = [r for r in allowed[g] if rng.random() < 0.5]
        if not m.any() and not refs:
            m[rng.integers(n)] = 1
        return (m, refs)

    def evaluate(forms):
        vals = []
        for g, (L, R) in enumerate(forms):
            a = (X @ L[0]) & 1
            for r in L[1]:
                a ^= vals[r]
            b = (X @ R[0]) & 1
            for r in R[1]:
                b ^= vals[r]
            vals.append(a & b)
        return vals

    def score(forms):
        vals = evaluate(forms)
        cols = [onemask] + [tomask(X[:, i]) for i in range(n)] + [tomask(v) for v in vals]
        sel = _solve_gf2(cols, ymask)
        if sel is not None:
            return 0, sel, vals
        # count residual mismatches greedily: least squares proxy = rank deficiency (cheap)
        best = P
        # random projections of the residual: number of points not explained by a partial solve
        return best, None, vals

    def err_count(forms):
        vals = evaluate(forms)
        cols = [onemask] + [tomask(X[:, i]) for i in range(n)] + [tomask(v) for v in vals]
        # exhaustive minimum distance from y to the span (Gray code over at most 2^(1+n+k) words)
        m = len(cols)
        cur = 0
        best = bin(ymask).count("1")
        for i in range(1, 1 << m):
            j = (i & -i).bit_length() - 1
            cur ^= cols[j]
            d = bin(cur ^ ymask).count("1")
            if d < best:
                best = d
                if best == 0:
                    break
        return best

    forms = [(random_form(g), random_form(g)) for g in range(k)]
    cur = err_count(forms)
    T = 2.0
    for it in range(iters):
        g = int(rng.integers(k))
        side = int(rng.integers(2))
        new = list(forms)
        L, R = new[g]
        f = L if side == 0 else R
        m, refs = f[0].copy(), list(f[1])
        if allowed[g] and rng.random() < 0.2:
            r = allowed[g][int(rng.integers(len(allowed[g])))]
            refs = [x for x in refs if x != r] if r in refs else refs + [r]
        else:
            m[int(rng.integers(n))] ^= 1
        if not m.any() and not refs:
            continue
        nf = (m, refs)
        new[g] = (nf, R) if side == 0 else (L, nf)
        e = err_count(new)
        if e <= cur or rng.random() < np.exp((cur - e) / T):
            forms, cur = new, e
        T = max(0.05, T * 0.9995)
        if cur == 0:
            break
    if cur:
        return None
    vals = evaluate(forms)
    cols = [onemask] + [tomask(X[:, i]) for i in range(n)] + [tomask(v) for v in vals]
    sel = _solve_gf2(cols, ymask)
    gates = []
    for g, (L, R) in enumerate(forms):
        gates.append(dict(left=[i for i in range(n) if L[0][i]] + [n + r for r in L[1]],
                          right=[i for i in range(n) if R[0][i]] + [n + r for r in R[1]]))
    out = []
    for j in range(1 + n + k):
        if sel >> j & 1:
            out.append(-1 if j == 0 else j - 1)
    return dict(gates=gates, outputs=[sorted(out)])
