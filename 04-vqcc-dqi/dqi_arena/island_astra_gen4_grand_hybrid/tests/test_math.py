# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Exercise the actual compiler's permutation on independently generated data."""

from contextlib import contextmanager
import random
import unittest
from decoder import Decoder
from field import Field, lin
from filters import polymul
from gates import Gates


class Symbolic(Decoder):
    def __init__(self, field, t):
        Gates.__init__(self, field, lambda _: None)
        self.t = t
        self.v = {}
        self.roots = {}

    def x(self, a):
        self.v[a] = 1 - self.v.get(a, 0)

    def cx(self, a, b):
        if self.v.get(a, 0):
            self.x(b)

    def ccx(self, a, b, t):
        if self.v.get(a, 0) and self.v.get(b, 0):
            self.x(t)

    def cswap(self, a, b, c):
        if self.v.get(a, 0):
            self.v[b], self.v[c] = self.v.get(c, 0), self.v.get(b, 0)

    def mask_cz(self, *args):
        pass

    def mask_z(self, *args):
        pass

    def get(self, x):
        return sum(self.v.get(b, 0) << i for i, b in enumerate(x))

    def put(self, x, a):
        for i, k in enumerate(x):
            self.v[k] = (a >> i) & 1
        return x

    def words(self, z):
        return [self.put(self.alloc(), x) for x in z]

    def vals(self, words):
        return [self.get(w) for w in words]

    def release(self, x):
        assert self.get(x) == 0, ("nonzero release", x, self.get(x))
        super().release(x)

    def measure(self, x):
        self.put(x, 0)
        self.release(x)
        return [None] * len(x)

    @contextmanager
    def reciprocal(self, a):
        b = self.put(self.alloc(), self.F.inv(self.get(a)))
        yield b
        self.measure(b)

    def product(self, a, b, t, *, left=None, right=None, out=None):
        def ap(c, v):
            return lin(c, v) if c else v

        v = self.F.mul(ap(left, self.get(a)), ap(right, self.get(b)))
        self.put(t, self.get(t) ^ ap(out, v))

    def product_phase(self, *args, **kwargs):
        pass

    def convolution(self, u, taps, v):
        self_x = self.vals(u)
        self_y = self.vals(taps)
        for x, z in zip(v, polymul(self.F, self_x, self_y)):
            self.put(x, self.get(x) ^ z)

    def correlations(self, x, y, t):
        a, b = self.vals(x), self.vals(y)
        for k, r in enumerate(t):
            v = self.get(r)
            for i, c in enumerate(a):
                v ^= self.F.mul(c, b[k + i])
            self.put(r, v)

    def evalp(self, p, x):
        acc = 0
        for c in reversed(p):
            acc = self.F.mul(acc, x) ^ c
        return acc

    def phase_sweep(self, u, e):
        U, E = self.vals(u), self.vals(e)
        for x, v in self.roots.items():
            w = self.evalp(E, x)
            expected = v
            for _ in range(3 * self.t - 1):
                expected = self.F.mul(expected, x)
            assert self.evalp(U, x) == 0
            assert w == expected, (self.t, len(self.roots), x, w, expected, U, E)


def probe(f, t, k, rng):
    d = Symbolic(f, t)
    mul = f.mul
    U = [rng.randint(1, f.n)]
    vals = [0] * t
    for x in rng.sample(range(1, f.n + 1), k):
        v = rng.randint(1, f.n)
        d.roots[x] = v
        U = polymul(f, U, [x, 1])
        for i in range(2 * t):
            v = mul(v, x)
            if i >= t:
                vals[i - t] ^= v
    U += [0] * (t + 1 - len(U))
    vals.reverse()
    u = d.words(U)
    y = d.words(vals)
    d.interpolate(u, y)
    assert d.vals(u) == U, (U, d.vals(u))
    assert d.vals(y) == vals, (vals, d.vals(y))
    assert d.peak - len(d.free) == (2 * t + 1) * f.m


class Arithmetic(unittest.TestCase):
    def test_roundtrip(self):
        for m, t, n in [(3, 3, 200), (6, 7, 500), (12, 35, 72)]:
            f = Field(m)
            rng = random.Random(30152)
            for i in range(n):
                with self.subTest(m=m, t=t, i=i):
                    probe(f, t, i % (t + 1), rng)


if __name__ == "__main__":
    unittest.main(failfast=True)
