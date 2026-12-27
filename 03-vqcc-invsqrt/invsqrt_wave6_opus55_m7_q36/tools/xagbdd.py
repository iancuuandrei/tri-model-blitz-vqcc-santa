# SPDX-License-Identifier: Apache-2.0
"""Fallback XAG builder (own code): Shannon decomposition with don't-cares, one AND per non-trivial MUX node.
Produces a circuit dict in the xagsyn format. Not minimal; used when exact synthesis is too slow."""
from __future__ import annotations


def build(f, n, order=None):
    """f: dict input tuple -> bit (care set). Returns circ (xagsyn format)."""
    order = list(order) if order is not None else list(range(n - 1, -1, -1))
    gates = []          # list of (La, Lb) where L = (const, set of inputs, set of gate ids)
    memo = {}

    def lin_const(c):
        return (c, frozenset(), frozenset())

    def lin_input(j):
        return (0, frozenset([j]), frozenset())

    def xor(L1, L2):
        return (L1[0] ^ L2[0], L1[1] ^ L2[1], L1[2] ^ L2[2])

    def rec(pts, depth):
        """pts: dict input -> bit restricted. returns a linear form (over inputs and gates)."""
        vals = set(pts.values())
        if not pts:
            return lin_const(0)
        if len(vals) == 1:
            return lin_const(vals.pop())
        # literal check: f == x_j or NOT x_j on the care set
        for j in range(n):
            if all(v == k[j] for k, v in pts.items()):
                return lin_input(j)
            if all(v == 1 - k[j] for k, v in pts.items()):
                return xor(lin_input(j), lin_const(1))
        key = frozenset(pts.items())
        if key in memo:
            return memo[key]
        var = order[depth]
        p0 = {k: v for k, v in pts.items() if k[var] == 0}
        p1 = {k: v for k, v in pts.items() if k[var] == 1}
        if not p0:
            out = rec(p1, depth + 1)
        elif not p1:
            out = rec(p0, depth + 1)
        else:
            L0 = rec(p0, depth + 1)
            L1 = rec(p1, depth + 1)
            dl = xor(L0, L1)
            if dl == lin_const(0):
                out = L0
            elif dl == lin_const(1):
                out = xor(L0, lin_input(var))
            else:
                gid = len(gates)
                gates.append((lin_input(var), dl))
                out = xor(L0, (0, frozenset(), frozenset([gid])))
        memo[key] = out
        return out

    outL = rec(dict(f), 0)
    k = len(gates)

    def conv(L, nprev):
        c, ins, gs = L
        return dict(c=c, a=[1 if j in ins else 0 for j in range(n)], b=[1 if g in gs else 0 for g in range(nprev)])
    circ = dict(n=n, k=k, gates=[(conv(La, i), conv(Lb, i)) for i, (La, Lb) in enumerate(gates)],
                out=conv(outL, k))
    return circ
