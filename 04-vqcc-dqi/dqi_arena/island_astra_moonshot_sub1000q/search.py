# SPDX-License-Identifier: Apache-2.0
"""In-place nine-point cosets and a binary phase form for the reciprocal."""
from contextlib import contextmanager, ExitStack
import field as f


class Search:
    def sign_at(self, even, odd, v, j):
        # e_j^-1 = x U'(x) V(x), where x U' is the odd part in characteristic 2.
        start = self.cls
        self.stage = 'root tests'
        self.xor(odd, even)
        with self.zero(even) as root:
            self.stage = 'denominator'
            d = self.alloc()
            self.product(odd, v, d)
            self.stage = 'inverse phase'
            with self.norm(d) as norm, self.reciprocal(norm, root) as k:
                self.xor(d[6:], d[:6])
                self.product_sign(d, k, range(12*j, 12*j+12), out=f.public)
                self.xor(d[6:], d[:6])
            self.product_sign(odd, v, self.measure(d))
        self.xor(odd, even)
        self.cls = start

    @contextmanager
    def radix3(self, a, b, c):
        # y0=a+b+c, y1=a+u*b+(1+u)*c, y2=y1+b+c
        self.xor(c, b)
        self.xor(a, c)
        self.linear(b, c, f.const(8))
        self.xor(b, a)
        self.xor(c, b)
        yield a, c, b
        self.xor(c, b)
        self.xor(b, a)
        self.linear(b, c, f.const(8))
        self.xor(a, c)
        self.xor(c, b)

    @contextmanager
    def transform9(self, coeff):
        z = [None] * 9
        folds = []
        for j, x in coeff:
            if z[j % 9] is None:
                z[j % 9] = x
            else:
                self.xor(x, z[j % 9])
                folds.append((x, z[j % 9]))
        with ExitStack() as base:
            for i in range(3):
                z[i::3] = base.enter_context(self.radix3(*z[i::3]))
            original = list(z)
            for i in (4, 5, 7, 8):
                z[i] = self.transform(z[i], f.const(f.antilog[455*(i//3)*(i%3)]))
            with ExitStack() as outer:
                result = [None]*9
                for i in range(3):
                    result[i::3] = outer.enter_context(self.radix3(*z[3*i:3*i+3]))
                yield result
            from synth import linear_plan
            for i in (4, 5, 7, 8):
                _, net = linear_plan(f.const(f.antilog[455*(i//3)*(i%3)]))
                for a, b in reversed(net):
                    self.cx(z[i][a], z[i][b])
                z[i] = original[i]
        for x, y in reversed(folds):
            self.xor(x, y)

    def search(self, u, v):
        if self.dry:
            self.sign_at(u[0], u[1], v[0], 0)
            for name in ('root tests', 'denominator', 'inverse phase'):
                if name in self.cost:
                    self.cost[name] *= self.m
            return
        if len(u) < 18 or self.m != 4095:
            for j in range(self.m):
                a, b, c = self.alloc(), self.alloc(), self.alloc()
                plan = [(word, c if row is v else (b if i % 2 else a),
                         f.const(f.antilog[i*j % 4095])) for row in (u, v) for i, word in enumerate(row)]
                for triplet in plan:
                    self.linear(*triplet)
                self.sign_at(a, b, c, j)
                for triplet in plan:
                    self.linear(*triplet)
                self.release(a, b, c)
            return
        for base in range(455):
            co = list(enumerate(u))
            with self.transform9(co[::2]) as a, self.transform9(co[1::2]) as b, self.transform9(enumerate(v)) as c:
                for r in range(9):
                    self.sign_at(a[r], b[r], c[r], base+455*r)
            for row in (u, v):
                for i in range(1, len(row)):
                    step = (1 if base != 454 else -454) * i
                    row[i] = self.transform(row[i], f.const(f.antilog[step % 4095]))
