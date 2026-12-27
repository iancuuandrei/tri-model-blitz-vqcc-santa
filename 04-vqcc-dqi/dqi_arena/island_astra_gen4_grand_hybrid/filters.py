# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Minimal multiplication-count convolution and its transpose over GF(2^m)."""

from functools import cache
from contextlib import contextmanager
from field import basis, xor


def polymul(f, p, q):
    ret = [0] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, b in enumerate(q):
            ret[i + j] ^= f.mul(a, b)
    return ret


@cache
def factors(f, n, k):
    """Rank n+k-1 using 0,...,n+k-3,infinity; return (left,right,output)."""
    t = n + k - 2
    assert t <= 1 << f.m

    def powers(a, length):
        v = [1]
        for j in range(1, length):
            v.append(f.mul(a, v[-1]))
        return v

    result = []
    poly = [1]
    for i in range(t):
        poly = polymul(f, poly, [i, 1])
    for i in range(t):
        num = [1]
        for j in range(t):
            if j != i:
                num = polymul(f, num, [j, 1])
        den = xor(f.mul(x, y) for x, y in zip(num, powers(i, t)))
        scale = f.inv(den)
        lag = [f.mul(x, scale) for x in num] + [0]
        result.append((powers(i, n), powers(i, k), lag))
    result.append(([0] * (n - 1) + [1], [0] * (k - 1) + [1], poly))
    return result


class Filters:
    @cache
    def const(self, c):
        return [self.F.mul(c, x) for x in basis(self.m)]

    @contextmanager
    def mix(self, q, weights, output=False):
        """Use a nonzero pivot in-place, or distribute a product out of it."""
        i = next(i for i, k in enumerate(weights) if k)
        c = weights[i]
        inv = self.F.inv(c)
        terms = []
        for j, w in enumerate(weights):
            if not w or i == j:
                continue
            col = self.const(self.F.mul(inv, w))
            a, b = (q[i], q[j]) if output else (q[j], q[i])
            self.linear(a, b, col)
            terms.append((a, b, col))
        yield q[i], c
        for a, b, col in terms:
            self.linear(a, b, col)

    def filter_product(self, x, y, z, a, b, c):
        if not any(c):
            return
        with self.mix(x, a) as (u, aa), self.mix(y, b) as (v, bb), self.mix(z, c, True) as (w, cc):
            scale = self.F.mul(self.F.mul(aa, bb), cc)
            self.product(u, v, w, out=self.const(scale))

    def convolution(self, u, taps, v):
        """v += (u * taps) mod X^len(v)."""
        n = len(v)
        if n < 3:
            for i, t in enumerate(v):
                for j, a in enumerate(taps[: i + 1]):
                    self.product(a, u[i - j], t)
            return
        for a, b, c in factors(self.F, n, len(taps)):
            self.filter_product(u[:n], taps, v, a, b, c[:n])

    def correlations(self, u, h, t):
        """Transpose the same tensor: t[k] ^= sum_i u[i]*h[i+k]."""
        assert len(h) == len(u) + len(t) - 1
        if not u:
            return
        for a, b, c in factors(self.F, len(u), len(t)):
            self.filter_product(u, h, t, a, c, b)
