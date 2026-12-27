# SPDX-License-Identifier: Apache-2.0
"""Boolean synthesis for the quotient prefix using the admissible normalized range."""

import numpy as np
from itertools import combinations


def solve(cols, z):
    basis = {}
    for j, w in enumerate(cols):
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a
            m ^= b
    out = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None
        a, b = basis[p]
        out ^= b
        z ^= a
    return out


def compact(inputs, z):
    key = sum(w << i for i, w in enumerate(inputs))
    ids, idx, inv = np.unique(key, return_index=True, return_inverse=True)
    if np.any(z[idx][inv] != z):
        return None
    return (
        [int.from_bytes(np.packbits((ids >> j) & 1), "big") for j in range(len(inputs))],
        int.from_bytes(np.packbits(z[idx]), "big"),
        int.from_bytes(np.packbits(np.ones(len(ids), int)), "big"),
    )


def anf(inputs, z, dmax=5):
    r = compact(inputs, z)
    if r is None:
        return
    inp, y, one = r
    cols = []
    keys = []
    for degree in range(dmax + 1):
        for g in combinations(range(len(inp)), degree):
            w = one
            for i in g:
                w &= inp[i]
            if w:
                cols.append(w)
                keys.append(g)
        x = solve(cols, y)
        if x is not None:
            return [k for i, k in enumerate(keys) if x >> i & 1]
