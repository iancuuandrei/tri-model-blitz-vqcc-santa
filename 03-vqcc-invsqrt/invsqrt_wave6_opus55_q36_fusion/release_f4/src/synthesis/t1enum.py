# SPDX-License-Identifier: Apache-2.0
"""Exact search of one-internal-gate programs: g0 = A & B (A, B nonzero linear forms over the inputs),
then the output is a quadratic form over (inputs, g0). For each g0, the consistent quadratic forms on the
care set form an affine space; the cost is 1 + min symplectic rank / 2 over that space (exhaustive when the
free dimension is small, greedy otherwise). Also reports the best flat (no internal gate) form.
usage: t1enum.py <care.pkl> [maxfree]
Writes <care>_t1.json with the best program in polynomial-graph form (gates/outputs)."""
import sys, pickle, itertools, json
import numpy as np

pats = pickle.load(open(sys.argv[1], "rb"))
MAXFREE = int(sys.argv[2]) if len(sys.argv) > 2 else 14
X = np.array(list(pats.keys()), np.uint8)
y = np.array([v[0] for v in pats.values()], np.uint8)
R, n = X.shape


def gf2_affine_space(A, b):
    """Return (particular solution, basis of nullspace) for A x = b over GF(2), or None."""
    A = A.copy() % 2
    b = b.copy() % 2
    M = np.concatenate([A, b[:, None]], 1).astype(np.uint8)
    rows, cols = M.shape
    piv = []
    r = 0
    for c in range(cols - 1):
        nz = np.nonzero(M[r:, c])[0]
        if not len(nz):
            continue
        p = r + nz[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        rt = np.nonzero(M[:, c])[0]
        rt = rt[rt != r]
        M[rt] ^= M[r]
        piv.append(c)
        r += 1
        if r == rows:
            break
    if np.any((M[:, :-1].sum(1) == 0) & (M[:, -1] == 1)):
        return None
    ncol = cols - 1
    x0 = np.zeros(ncol, np.uint8)
    for i, c in enumerate(piv):
        x0[c] = M[i, -1]
    free = [c for c in range(ncol) if c not in set(piv)]
    basis = []
    for f in free:
        v = np.zeros(ncol, np.uint8)
        v[f] = 1
        for i, c in enumerate(piv):
            v[c] = M[i, f]
        basis.append(v)
    return x0, basis


def rank2(mat):
    M = mat.copy()
    r = 0
    rows, cols = M.shape
    for c in range(cols):
        nz = np.nonzero(M[r:, c])[0]
        if not len(nz):
            continue
        p = r + nz[0]
        if p != r:
            M[[r, p]] = M[[p, r]]
        rt = np.nonzero(M[:, c])[0]
        rt = rt[rt != r]
        M[rt] ^= M[r]
        r += 1
        if r == rows:
            break
    return r


def solve_with(extra_cols, nvar):
    """Variables: inputs (n) + extra (len(extra_cols)); monomials 1, x_i, x_i x_j (i<j)."""
    V = np.concatenate([X] + [c[:, None] for c in extra_cols], 1) if extra_cols else X
    m = V.shape[1]
    pairs = list(itertools.combinations(range(m), 2))
    cols = [np.ones(R, np.uint8)] + [V[:, i] for i in range(m)] + [V[:, i] & V[:, j] for i, j in pairs]
    A = np.stack(cols, 1).astype(np.uint8)
    sol = gf2_affine_space(A, y)
    if sol is None:
        return None
    x0, basis = sol
    npair0 = 1 + m

    def rk(x):
        M = np.zeros((m, m), np.uint8)
        for t, (i, j) in enumerate(pairs):
            if x[npair0 + t]:
                M[i, j] = M[j, i] = 1
        return rank2(M) // 2

    best = (rk(x0), x0)
    if len(basis) <= MAXFREE:
        for mask in range(1, 1 << len(basis)):
            x = x0.copy()
            for i, bv in enumerate(basis):
                if mask >> i & 1:
                    x ^= bv
            r = rk(x)
            if r < best[0]:
                best = (r, x)
    else:
        # greedy descent over the basis
        cur = best
        improved = True
        while improved:
            improved = False
            for bv in basis:
                x = cur[1] ^ bv
                r = rk(x)
                if r < cur[0]:
                    cur = (r, x)
                    improved = True
        best = cur
    return best, pairs, m, len(basis)


flat = solve_with([], n)
print("flat:", None if flat is None else ("products", flat[0][0], "free", flat[3]), flush=True)
lin = [v for v in itertools.product([0, 1], repeat=n) if any(v)]
L = [(np.array(v, np.uint8), (X @ np.array(v, np.uint8)) % 2) for v in lin]
best = None
cnt = 0
for ia in range(len(L)):
    for ib in range(ia + 1, len(L)):
        g = (L[ia][1] & L[ib][1]).astype(np.uint8)
        res = solve_with([g], n + 1)
        cnt += 1
        if res is None:
            continue
        (r, x), pairs, m, nfree = res
        k = 1 + r
        if best is None or k < best[0]:
            best = (k, ia, ib, x, pairs, m, nfree)
            print("k", k, "g0 =", lin[ia], "&", lin[ib], "free", nfree, flush=True)
print("searched", cnt, "best k", None if best is None else best[0], flush=True)
if best is not None:
    k, ia, ib, x, pairs, m, nfree = best
    # build polynomial-graph program: gate0 = A & B; output = const + linear + products from the quadratic form
    A = [i for i in range(n) if lin[ia][i]]
    B = [i for i in range(n) if lin[ib][i]]
    gates = [dict(left=A, right=B)]
    npair0 = 1 + m
    terms = []
    if x[0]:
        terms.append(())
    for i in range(m):
        if x[1 + i]:
            terms.append((i,))
    for t, (i, j) in enumerate(pairs):
        if x[npair0 + t]:
            terms.append((i, j))
    json.dump(dict(n=n, k=k, gate0=[A, B], terms=terms), open(sys.argv[1].replace(".pkl", "_t1.json"), "w"))
    print("terms", terms)
