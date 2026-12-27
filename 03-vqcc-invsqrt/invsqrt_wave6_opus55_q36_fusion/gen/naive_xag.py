# SPDX-License-Identifier: Apache-2.0
"""A simple (not minimal) XAG for a partial Boolean function: f = f0 xor x (f0 xor f1) Shannon steps,
with constant and literal leaves. Only for tests; production programs come from xagsat."""


def build(pats, n):
    gates = []

    def form_const(c):
        return [-1] if c else []

    def rec(points, var):
        # points: dict input tuple -> output bit, restricted so far
        vals = set(points.values())
        if len(vals) <= 1:
            return form_const(vals.pop() if vals else 0)
        # literal leaf: f == x_j or not x_j on all points
        for j in range(n):
            if all(p[j] == y for p, y in points.items()):
                return [j]
            if all(p[j] != y for p, y in points.items()):
                return [j, -1]
        while var < n and len({p[var] for p in points}) < 2:
            var += 1
        assert var < n, "inconsistent"
        p0 = {p: y for p, y in points.items() if p[var] == 0}
        p1 = {p: y for p, y in points.items() if p[var] == 1}
        f0 = rec(p0, var + 1)
        f1 = rec(p1, var + 1)
        # f = f0 ^ x (f0 ^ f1); f0 and f1 are affine forms over inputs and gates
        diff = sorted(set(f0) ^ set(f1))
        if not diff:
            return f0
        if diff == [-1]:
            return sorted(set(f0) ^ {var})
        right = [j for j in diff if j != -1]
        const = -1 in diff
        # x AND (form): the constant in a factor becomes x itself
        gates.append(dict(left=[var], right=right))
        g = n + len(gates) - 1
        out = set(f0) ^ {g}
        if const:
            out ^= {var}
        return sorted(out)

    out = rec({p: y[0] for p, y in pats.items()}, 0)
    return dict(gates=gates, outputs=[out])
