# SPDX-License-Identifier: Apache-2.0
"""Compact compiled decoder for the fixed 70-word syndrome."""
from contextlib import contextmanager
import field as f
from series import Series
from synth import Circuit
from search import Search
from functools import cache


@cache
def interpolate(n, k):
    """Exact length-n by length-k product through P1(F4) for n+k-1 <= 5."""
    roots = (0, 1, 8, 9)[:n+k-2]
    def factor(exclude):
        coeff = [1]
        for root in roots:
            if root != exclude:
                coeff = list(map(int.__xor__, [0]+coeff, [f.mul(root, v) for v in coeff]+[0]))
        return coeff
    terms = []
    for r in roots:
        weights = factor(r)
        scale = f.inv(f.fold(f.mul(a, b) for a, b in zip(weights, f.powers(r, len(weights), f.mul))))
        terms.append((tuple(f.powers(r, n, f.mul)), tuple(f.powers(r, k, f.mul)),
                      tuple(f.mul(a, scale) for a in weights)+(0,)))
    terms.append(((0,)*(n-1)+(1,), (0,)*(k-1)+(1,), tuple(factor(None))))
    return terms


class Decoder(Series, Search, Circuit):
    def dot(self, u, h, start):
        x = self.alloc()
        for i, a in enumerate(u):
            self.product(a, h[start+i], x)
        return x

    def forget_dot(self, u, h, start, x):
        mask = self.measure(x)
        for i, a in enumerate(u):
            self.product_sign(a, h[start+i], mask)

    @contextmanager
    def basis_mix(self, words, weights, output=False):
        j = next(i for i, x in enumerate(weights) if x)
        scale = weights[j]
        ops = []
        for i, x in enumerate(weights):
            if i != j and x:
                a, b = words[i], words[j]
                ops.append((b if output else a, a if output else b, f.const(f.mul(x, f.inv(scale)))))
        for op in ops:
            self.linear(*op)
        yield words[j], scale
        for op in reversed(ops):
            self.linear(*op)

    def update(self, u, v, p, q):
        for i in range(0, len(v), 4):
            n = min(len(v)-i, 4)
            for x, y, z in interpolate(n, 2):
                dst = v[i:i+n+1]
                if not any(z[:len(dst)]):
                    continue
                with (self.basis_mix(u[i:i+n], x) as (a, ax),
                      self.basis_mix([q, p], y) as (b, by),
                      self.basis_mix(dst, z[:len(dst)], True) as (c, cz)):
                    self.product(a, b, c, out=f.const(f.mul(ax, f.mul(by, cz))))

    def local_update(self, u, v, t, s):
        if not v:
            return
        with self.reciprocal(u[-1]) as ia, self.times(t, ia) as p:
            self.product(u[-2], p, s)
            with self.times(s, ia) as q:
                self.update(u, v, p, q)
            self.product(u[-2], p, s)

    def local_forward(self, h, k):
        a = self.alloc()
        self.flip(a[:1])
        u, v, log = [a], [], []
        for j in range(k):
            d = self.dot(u, h, j)
            hold = self.measure(h[j])
            h[j] = None
            t = self.alloc()
            with self.reciprocal(d) as x:
                self.xor(x, t)
            m = self.measure(d)
            e = self.dot(u, h, j+1)
            s = self.alloc()
            self.product(e, t, s, right=f.squared())
            self.forget_dot(u, h, j+1, e)
            self.local_update(u, v, t, s)
            with self.zero(t) as halted:
                for x, y in zip(u, v+[s]):
                    self.swap_if(halted, x, y)
            u, v = v + [s, t], u
            log.append((hold, m))
        return u, v, log

    def local_backward(self, h, u, v, log):
        for j in reversed(range(len(log))):
            (hold, md) = log[j]
            s, t = u[-2:]
            u, v = v, u[:-2]
            with self.zero(t) as halted:
                for x, y in zip(u, v+[s]):
                    self.swap_if(halted, x, y)
            self.local_update(u, v, t, s)
            e = self.dot(u, h, j+1)
            self.product_sign(e, t, self.measure(s), right=f.squared())
            self.forget_dot(u, h, j+1, e)
            d = self.alloc()
            with self.reciprocal(t) as x:
                self.xor(x, d)
            self.phase(d, md)
            with self.reciprocal(d) as x:
                self.phase(x, self.measure(t))
            # The first nonzero low coefficient fixes the missing symbol.
            # If U_0=0, use the preceding orthogonality equation instead.
            h[j] = self.alloc()
            if not j:
                self.xor(d, h[j])
            else:
                with self.zero(u[0]) as low:
                    for i in range(j):
                        self.swap_if(low, u[i], u[i+1])
                    z = self.alloc()
                    self.xor(d, z)
                    for x, y in zip(d, z):
                        self.ccx(low, x, y)
                    for i in range(1, j+1):
                        self.product(u[i], h[j+i], z)
                    with self.reciprocal(u[0]) as a:
                        self.product(z, a, h[j])
                    mask = self.measure(z)
                    self.phase(d, mask)
                    for x, y in zip(d, mask):
                        self.cphase(low, x, y)
                    for i in range(1, j+1):
                        self.product_sign(u[i], h[j+i], mask)
                    for i in reversed(range(j)):
                        self.swap_if(low, u[i], u[i+1])
            self.phase(h[j], hold)
            self.forget_dot(u, h, j, d)
        self.flip(u[0][:1])
        self.release(u[0])

    def aggregate(self, u, v, p, q):
        # Two leading coefficients overwrite the two input quotient words.
        self.update(u, v, p, q)
        if v:
            with self.unit_inverse(u[-1]) as ia:
                q = self.rescale(q, u[-1], ia)
                self.product(p, u[-2], q)
                p = self.rescale(p, u[-1], ia)
        r = v + [q]
        with self.zero(p) as stop:
            for x, y in zip(u, r):
                self.swap_if(stop, x, y)
        return r+[p], u

    def disaggregate(self, new, u):
        p, q = new[-1], new[-2]
        with self.zero(p) as stop:
            for x, y in zip(u, new[:-1]):
                self.swap_if(stop, x, y)
        v = new[:-2]
        if v:
            with self.unit_inverse(u[-1]) as ia:
                p = self.rescale(p, ia, u[-1])
                self.product(p, u[-2], q)
                q = self.rescale(q, ia, u[-1])
        self.update(u, v, p, q)
        return u, v, p, q

    def run(self, chunks, skip_search=False):
        assert sum(chunks)*2 == self.n
        h = self.start()
        u, v = [], []
        pos = 0
        for size in chunks:
            part = h[pos:]
            if len(part) > size*2:
                self.reset_block(part, size-1, False)
            h[pos:] = part
            self.stage = 'short quotients'
            here = h[pos:pos+size*2]
            count = 2*size - 2*int(len(part) > size*2)
            raw = here[:count]
            self.scalar_steps(raw)
            here[:count] = raw
            self.stage = 'locator synthesis'
            if not pos:
                x0 = self.alloc()
                self.flip(x0[:1])
                u = [x0]
            for i in range(0, len(here), 2):
                u, v = self.aggregate(u, v, *here[i:i+2])
            pos += 2*size
        if not skip_search:
            self.search(u, v)
        for size in reversed(chunks):
            self.stage = 'locator synthesis'
            here = []
            for _ in range(size):
                u, v, p, q = self.disaggregate(u, v)
                here[:0] = [p, q]
            self.stage = 'short quotients'
            count = 2*size - 2*int(pos < self.n)
            raw = here[:count]
            self.scalar_steps(raw, True)
            here[:count] = raw
            h[pos-len(here):pos] = here
            if pos == len(here):
                self.flip(x0[:1])
                self.release(x0)
            if pos < self.n:
                part = h[pos-len(here):]
                self.reset_block(part, size-1, True)
                h[pos-len(here):] = part
            pos -= len(here)
        self.finish(h)
