# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Synthesize a rank 42 multiplier over GF(4) in the working tower basis."""

from field import inverse, lin, rows


def crt42(f):
    # Residues at 0,1,w,w+1,infinity and three quadratic places.
    # An element of GF(4) is encoded by the two low bits of an integer.
    small = [0, 1, 8, 9]

    def mul(a, b):
        return small.index(f.mul(small[a], small[b]))

    quadratics = [
        (b, c)
        for b in range(1, 4)
        for c in range(1, 4)
        if all(mul(x, x) ^ mul(b, x) ^ c for x in range(4))
    ][:3]

    def project(i, scale, degree):
        out = 0
        for j in range(4):
            value = scale
            for _ in range(i):
                value = mul(value, j)
            out |= value << (2 * j)
        if i == degree:
            out |= scale << 8
        for j, (b, c) in enumerate(quadratics):
            lo, hi = scale, 0
            for _ in range(i):
                lo, hi = mul(hi, c), lo ^ mul(hi, b)
            out |= (lo | (hi << 2)) << (10 + 4 * j)
        return out

    # Embed the formal variable in GF(4096) at the primitive element.
    embed = [f.mul(lin(f.to_internal, f.exp[i]), s) for i in range(11) for s in (1, 8)]
    left = [project(i, s, 5) for i in range(6) for s in (1, 2)]
    right = [project(i, s, 10) for i in range(11) for s in (1, 2)]
    inputs = rows([lin(left, x) for x in inverse(embed[:12])], 22)
    lift = [lin(embed, x) for x in inverse(right)]
    terms = []

    def scatter(pair, index, mask):
        a, b = pair
        w = lin(lift, mask << index)
        v = lin(lift, (mul(mask & 3, 2) | (mul(mask >> 2, 2) << 2)) << index)
        terms.extend([(a, a, w ^ v), (b, b, w), (a ^ b, a ^ b, v)])

    for j in range(0, 10, 2):
        scatter(inputs[j : j + 2], j, 1)
    for k, (b, c) in enumerate(quadratics):
        j = 10 + k * 4
        low, high = inputs[j : j + 2], inputs[j + 2 : j + 4]
        scatter(low, j, 1 | (1 << 2))
        scatter(high, j, c | ((b ^ 1) << 2))
        scatter([x ^ y for x, y in zip(low, high)], j, 1 << 2)
    assert len(terms) == 42
    return terms
