# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""A streaming kickmix generator. Qubit addresses are reused at last use."""

from collections import Counter
from contextlib import contextmanager
from functools import cache
from field import bits, basis, lin, rows


def linear_network(cols, q):
    """Synthesize an invertible linear transform. Permutations cost wire names."""
    a = rows(cols, len(cols))
    edges = []
    order = []
    unused = set(range(len(q)))
    for i in range(len(q)):
        p = min((k for k in unused if (a[k] >> i) & 1), key=lambda k: (a[k].bit_count(), k))
        order.append(p)
        unused.remove(p)
        for k in range(len(q)):
            if k != p and (a[k] >> i) & 1:
                a[k] ^= a[p]
                edges.append((p, k))
    output = [0] * len(q)
    for i, k in enumerate(order):
        output[k] = q[i]
    return output, [(output[u], output[v]) for u, v in reversed(edges)]


class Gates:
    def __init__(self, field, emit, first_bit=0):
        self.F = field
        self.m = field.m
        self.emit = emit
        self.bits = first_bit
        self.peak = 0
        self.pool = []
        self.free = set()
        self.cost = Counter()
        self.epoch = "setup"
        self.peak_log = Counter()

    def tag(self, name):
        self.epoch = name

    def alloc(self, d=None):
        d = self.m if d is None else d
        q = []
        for _ in range(d):
            if self.pool:
                k = self.pool.pop()
                self.free.remove(k)
            else:
                k = self.peak
                self.peak += 1
            q.append(k)
        self.peak_log[self.epoch] = max(self.peak_log[self.epoch], self.peak - len(self.free))
        return q

    def release(self, q):
        for k in reversed(q):
            assert k not in self.free
            self.pool.append(k)
            self.free.add(k)

    def x(self, a):
        self.emit(f"X q{a}\n")

    def cx(self, a, b):
        self.emit(f"CX q{a} q{b}\n")

    def ccx(self, a, b, t):
        self.cost[self.epoch] += 1
        self.emit(f"CCX q{a} q{b} q{t}\n")

    def swap(self, a, b):
        if a != b:
            self.emit(f"SWAP q{a} q{b}\n")

    def cswap(self, c, a, b):
        self.cost[self.epoch] += 1
        self.emit(f"CSWAP q{c} q{a} q{b}\n")

    def mask_z(self, q, b):
        self.emit(f"Z q{q} if b{b}\n")

    def mask_cz(self, x, y, b):
        self.emit(f"CZ q{x} q{y} if b{b}\n")

    def measure(self, q):
        mask = list(range(self.bits, self.bits + len(q)))
        self.bits += len(q)
        for a, b in zip(q, mask):
            self.emit(f"HMR q{a} b{b}\n")
        self.release(q)
        return mask

    def zvec(self, q, mask):
        for a, b in zip(q, mask, strict=True):
            self.mask_z(a, b)

    def linear(self, a, t, cols, erase=False):
        for u, col in zip(a, cols, strict=True):
            for i in bits(col):
                if erase:
                    self.mask_z(u, t[i])
                else:
                    self.cx(u, t[i])

    def add(self, a, t):
        for x, y in zip(a, t, strict=True):
            self.cx(x, y)

    def network(self, edges, rev=False):
        for a, b in reversed(edges) if rev else edges:
            self.cx(a, b)

    @contextmanager
    def parity(self, q, mask, transpose=False):
        a, *others = [q[k] for k in bits(mask)]
        for b in others:
            if transpose:
                self.cx(a, b)
            else:
                self.cx(b, a)
        yield a
        for b in others:
            if transpose:
                self.cx(a, b)
            else:
                self.cx(b, a)

    @cache
    def mul_table(self, left, right, out):
        return [
            (i, j, k)
            for i, a in enumerate(left)
            for j, b in enumerate(right)
            for k in bits(lin(out, self.F.mul(a, b)))
        ]

    def product_phase(self, a, b, mask, *, left=None, right=None, out=None):
        """Kick a binary bilinear form back directly using Clifford gates."""
        tab = self.mul_table(
            tuple(left or basis(len(a))),
            tuple(right or basis(len(b))),
            tuple(out or basis(len(mask))),
        )
        for i, j, k in tab:
            self.mask_cz(a[i], b[j], mask[k])

    @cache
    def decomposed(self, n, left, right, out):
        def adj(cols, x):
            return sum(((c & x).bit_count() % 2) << j for j, c in enumerate(cols))

        return [(adj(left, x), adj(right, y), lin(out, z)) for x, y, z in self.F.tensor[n]]

    def product(self, a, b, t, *, left=None, right=None, out=None):
        n = len(a)
        assert n == len(b) == len(t)
        terms = self.decomposed(
            n, tuple(left or basis(n)), tuple(right or basis(n)), tuple(out or basis(n))
        )
        for x, y, z in terms:
            if x and y and z:
                with self.parity(a, x) as u, self.parity(b, y) as v, self.parity(t, z, True) as w:
                    self.ccx(u, v, w)

    def gate_word(self, flag, a, t, erase=False):
        for x, y in zip(a, t, strict=True):
            if erase:
                self.mask_cz(flag, x, y)
            else:
                self.ccx(flag, x, y)

    @contextmanager
    def conjunction(self, q):
        data = [q[0]]
        for x in q[1:]:
            (w,) = self.alloc(1)
            self.ccx(x, data[-1], w)
            data.append(w)
        yield data[-1]
        for x in reversed(q[1:]):
            (b,) = self.measure([data.pop()])
            self.mask_cz(x, data[-1], b)

    @contextmanager
    def zero(self, q):
        for x in q:
            self.x(x)
        with self.conjunction(q) as z:
            for x in q:
                self.x(x)
            yield z
            for x in q:
                self.x(x)
        for x in q:
            self.x(x)

    @contextmanager
    def norm(self, q):
        """a+b*w -> a^2+a*b+k*b^2, w^2=w+k."""
        n = len(q) // 2
        a, b = q[:n], q[n:]
        k = {3: 1, 6: 8}[n]
        ca = self.F.sq(n)
        cb = [self.F.mul(k, t) for t in ca]
        t = self.alloc(n)
        self.linear(a, t, ca)
        self.linear(b, t, cb)
        self.product(a, b, t)
        yield t
        mask = self.measure(t)
        self.product_phase(a, b, mask)
        self.linear(b, mask, cb, True)
        self.linear(a, mask, ca, True)

    def inv3(self, a, t, erase=False):
        # x^-1=x^6 over GF(8) is quadratic in the three coordinates.
        for i, u in enumerate(a):
            r = self.F.inv(1 << i)
            for k in bits(r):
                (self.mask_z if erase else self.cx)(u, t[k])
            for j in range(i):
                w = self.F.inv((1 << i) ^ (1 << j)) ^ r ^ self.F.inv(1 << j)
                if erase:
                    for k in bits(w):
                        self.mask_cz(a[j], u, t[k])
                else:
                    with self.parity(t, w, True) as target:
                        self.ccx(a[j], u, target)

    @contextmanager
    def reciprocal(self, q, flag=None):
        """Keeps a tower of norms live while a consumer uses the inverse."""
        d = len(q)
        if d == 4:
            assert flag is None
            # x^14=(x*x^2)^4*x^2, including x=0.
            sq = self.F.sq(4)
            fourth = [lin(sq, v) for v in sq]
            tmp, t = self.alloc(), self.alloc()
            # Use a distinct copy because the product tensor assumes
            # disjoint source registers.
            other = self.alloc()
            self.linear(q, other, sq)
            self.product(q, other, tmp)
            self.product(tmp, other, t, left=fourth)
            yield t
            self.product_phase(tmp, other, self.measure(t), left=fourth)
            self.product_phase(q, other, self.measure(tmp))
            self.linear(q, other, sq)
            self.release(other)
            return
        if d == 3:
            t = self.alloc(3)
            self.inv3(q, t)
            if flag is None:
                yield t
            else:
                masked = self.alloc(3)
                self.gate_word(flag, t, masked)
                yield masked
                self.gate_word(flag, t, self.measure(masked), True)
            self.inv3(q, self.measure(t), True)
            return
        n = d // 2
        a, b = q[:n], q[n:]
        with self.norm(q) as norm, self.reciprocal(norm, flag) as e:
            t = self.alloc(d)
            self.product(b, e, t[n:])
            self.add(t[n:], t[:n])
            self.product(a, e, t[:n])
            yield t
            self.add(t[n:], t[:n])
            mask = self.measure(t)
            self.product_phase(a, e, mask[:n])
            self.product_phase(b, e, mask[n:])

    def del_inv_clean(self, q, t):
        """Clear a standalone reciprocal via the half-size norm inverse (36 CCX)."""
        if len(q) not in (6, 12):
            with self.reciprocal(q) as inv:
                self.zvec(inv, self.measure(t))
            return
        n = len(q) // 2
        with self.norm(q) as norm, self.reciprocal(norm) as e:
            self.add(t[n:], t[:n])
            mask = self.measure(t)
            self.product_phase(q[:n], e, mask[:n])
            self.product_phase(q[n:], e, mask[n:])

    def inv_into(self, q, t):
        """XOR the reciprocal into t, using 18 additional bits at b=12."""
        if len(q) not in (6, 12):
            with self.reciprocal(q) as inv:
                self.add(inv, t)
            return
        n = len(q) // 2
        with self.norm(q) as norm, self.reciprocal(norm) as e:
            self.add(t[n:], t[:n])
            self.product(q[n:], e, t[n:])
            self.add(t[n:], t[:n])
            self.product(q[:n], e, t[:n])
