# SPDX-License-Identifier: Apache-2.0
"""Exhaustive minimum transvection networks for the zero-fill shift on small L (GF(2) linear gates
I + u v^T with v.u = 0, each controlled by an arbitrary function of k)."""
import itertools, sys

def mats(L):
    out = []
    for u in range(1, 1 << L):
        for v in range(1, 1 << L):
            if bin(u & v).count('1') % 2 == 0:
                out.append((u, v))
    return out

def apply(cols, g):
    u, v = g
    # columns = images of basis vectors; new col = col ^ u*(v.col)
    return tuple(c ^ (u if bin(v & c).count('1') & 1 else 0) for c in cols)

def solve(L, K, n):
    G = mats(L)
    ident = tuple(1 << i for i in range(L))
    # target for class k: image of e_i = e_{i+k} for i < L-k
    def good(cols, k):
        return all(cols[i] == 1 << (i + k) for i in range(L - k))
    # depth-first over gate sequences; maintain for each class the set of reachable column tuples
    # restricted to the first L-k basis images (only those matter)
    def restrict(cols, k):
        return cols[:L - k]
    start = [frozenset([restrict(ident, k)]) for k in range(1, K + 1)]
    seen_fail = set()
    def rec(depth, states, seq):
        if all(any(all(c[i] == 1 << (i + k) for i in range(L - k)) for c in st) for k, st in zip(range(1, K + 1), states)):
            return seq
        if depth == n:
            return None
        key = (depth, tuple(states))
        if key in seen_fail:
            return None
        for g in G:
            new = []
            for st in states:
                s2 = set(st)
                for c in st:
                    s2.add(apply(c, g))
                new.append(frozenset(s2))
            r = rec(depth + 1, new, seq + [g])
            if r:
                return r
        seen_fail.add(key)
        return None
    return rec(0, start, [])

L, K, n = map(int, sys.argv[1:4])
r = solve(L, K, n)
print(L, K, n, 'FOUND' if r else 'none', r)
