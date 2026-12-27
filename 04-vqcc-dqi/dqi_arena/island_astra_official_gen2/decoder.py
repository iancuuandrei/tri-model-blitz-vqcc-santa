# SPDX-License-Identifier: Apache-2.0
"""A reversible continued-fraction DQI decoder with a shifted Forney evaluator."""

from contextlib import contextmanager, ExitStack
from field import Field, bits, basis, lin
from filters import Filters, factors
from gates import Gates, linear_network


class Decoder(Filters, Gates):
    def __init__(self, m, t, emit, *, streamed=False):
        super().__init__(Field(m), emit, m * ((1 << m) - 1))
        self.t = t
        self.streamed = streamed

    def begin(self):
        h = [self.alloc() for _ in range(2 * self.t)]
        for i, word in enumerate(h):
            self.emit(f'REGISTER r{i} "S{i}"\n')
            for x in word:
                self.emit(f"APPEND_TO_REGISTER q{x} r{i}\n")
            h[i], net = linear_network(self.F.to_internal, word)
            self.network(net)
        for j in range(self.F.n):
            name = len(h) + j
            self.emit(f'REGISTER r{name} "E{j}"\n')
            for x in range(self.m * j, self.m * (j + 1)):
                self.emit(f"APPEND_TO_REGISTER b{x} r{name}\n")
        self.h = h
        return h

    def finish(self, h):
        self.tag("restore")
        for i, a in enumerate(h):
            h[i], net = linear_network(self.F.to_public, a)
            self.network(net)
        wires = sum(h, [])
        assert len(set(wires)) == self.peak - len(self.free) == 2 * self.m * self.t
        pos = {k: i for i, k in enumerate(wires)}
        for i, k in enumerate(wires):
            if k != i:
                self.swap(k, i)
                if i in pos:
                    wires[pos[i]] = k
                    pos[k] = pos[i]
                else:
                    del pos[k]
                pos[i] = i
                wires[i] = i

    def orient(self, u, v, top):
        """After a vanished pivot keep the valid locator and pad both rows."""
        with self.zero(top) as z:
            for a, b in zip(u, v, strict=True):
                for x, y in zip(a, b, strict=True):
                    self.cswap(z, x, y)

    @contextmanager
    def pivot(self, u):
        """[U_j=0] in one bit. Temporarily reuse zero-test work below."""
        (flag,) = self.alloc(1)
        with self.zero(u[-1]) as z:
            self.cx(z, flag)
        yield flag
        with self.zero(u[-1]) as z:
            self.cx(z, flag)
        self.release([flag])

    def rotate(self, u, skip, reverse=False):
        for i in reversed(range(min(2, len(u) - 1))) if reverse else range(min(2, len(u) - 1)):
            for x, y in zip(u[-1 - i], u[-2 - i]):
                self.cswap(skip, x, y)

    def erase_qbuf(self, buf, p, b, second):
        m = self.measure(buf)
        self.zvec(second, m)
        self.product_phase(p, b, m)

    def initial(self, h, one):
        # The first update has U=1, V=0. Both leading slots also handle h0=0.
        self.tag("initial quotient")
        top = self.alloc()
        with self.reciprocal(h[0]) as inv:
            self.add(inv, top)
        low = self.alloc()
        self.product(top, h[1], low, left=self.F.sq(self.m))
        mask = self.measure(h[0])
        h[0] = None
        self.orient(one, [low], top)
        return [low, top], one, mask

    def restore_initial(self, new, one, h, mask):
        self.tag("reverse initial quotient")
        low, top = new
        self.orient(one, [low], top)
        self.product_phase(top, h[1], self.measure(low), left=self.F.sq(self.m))
        h[0] = self.alloc()
        with self.reciprocal(top) as inv:
            self.add(inv, h[0])
        self.zvec(h[0], mask)
        with self.reciprocal(h[0]) as inv:
            self.zvec(inv, self.measure(top))
        return one, []

    def front(self, j, u, h):
        # A completed locator already annihilates every remaining moment.
        d, f, third = self.alloc(), self.alloc(), self.alloc()
        self.correlations(u[:-1], h[j : 2 * j + 2], [d, f, third])
        self.product(u[-1], h[2 * j], d)
        self.product(u[-1], h[2 * j + 1], f)
        top = self.alloc()
        with self.reciprocal(d) as inv:
            self.add(inv, top)
        second = self.alloc()
        self.product(top, f, second, left=self.F.sq(self.m))
        self.tag_tail(j, u, h, f, 1)
        return top, second, d, third

    @contextmanager
    def select(self, bit, a, b):
        """Conditional word, with Clifford-only cleanup."""
        t = self.alloc()
        if b is not None:
            self.add(b, a)
        self.gate_word(bit, a, t)
        if b is not None:
            self.add(b, a)
        self.add(a, t)
        yield t
        self.add(a, t)
        mask = self.measure(t)
        self.gate_word(bit, a, mask, True)
        if b is not None:
            self.gate_word(bit, b, mask, True)

    @contextmanager
    def short_inverse(self, a, compact):
        if not compact:
            with self.reciprocal(a) as inv:
                yield inv
            return
        word = self.alloc()
        with self.reciprocal(a) as inv:
            self.add(inv, word)
        yield word
        mask = self.measure(word)
        with self.reciprocal(a) as inv:
            self.zvec(inv, mask)

    def filter_taps(self, u, v, top, second, aux):
        j = len(v)
        with self.pivot(u) as skip, ExitStack() as stack:
            narrow = j >= self.t - 8
            if narrow:
                self.rotate(u, skip)
                a, b = u[-1], u[-2]
            else:
                a = stack.enter_context(self.select(skip, u[-1], u[-2]))
                b = stack.enter_context(self.select(skip, u[-2], u[-3] if j >= 2 else None))
            with self.short_inverse(a, j >= self.t - 6) as inv:
                p, buf, q = self.alloc(), self.alloc(), self.alloc()
                self.product(top, inv, p)
                self.add(second, buf)
                self.product(p, b, buf)
                self.product(buf, inv, q)
                keep = j < self.t - 10
                if not keep:
                    self.erase_qbuf(buf, p, b, second)
                if j >= 3:
                    self.product(u[-4], p, aux)
                self.product(b, q, aux)
                raw, r = self.alloc(), self.alloc()
                self.product(inv, aux, raw)
                self.gate_word(skip, raw, r)
                for left in (q, p):
                    for x, y in zip(left, r):
                        self.cswap(skip, x, y)
                if narrow:
                    self.rotate(u, skip, True)
                self.convolution(u, [q, p, r], v)
                if narrow:
                    self.rotate(u, skip)
                for left in (p, q):
                    for x, y in zip(left, r):
                        self.cswap(skip, x, y)
                self.gate_word(skip, raw, self.measure(r), True)
                self.product_phase(inv, aux, self.measure(raw))
                mask = self.measure(aux)
                if j >= 3:
                    self.product_phase(u[-4], p, mask)
                self.product_phase(b, q, mask)
                if not keep:
                    buf = self.alloc()
                    self.add(second, buf)
                    self.product(p, b, buf)
                self.product_phase(buf, inv, self.measure(q))
                self.erase_qbuf(buf, p, b, second)
                self.product_phase(top, inv, self.measure(p))
            if narrow:
                self.rotate(u, skip, True)
        return mask

    def update(self, u, v, top, second, aux):
        if len(v) == 2:
            # When h0=h1=0, U=1, V=0. Solve all three Hankel equations
            # explicitly. The high two coefficients are already correct.
            # The linear coefficient is aux. The constant term simplifies
            # to top^2*h5 + second^2*h3 in characteristic two.
            self.tag("initial cubic")
            sq = self.F.sq(self.m)
            with self.zero(u[1] + u[2]) as jump:
                self.gate_word(jump, aux, v[1])
                const = self.alloc()
                self.product(top, self.h[5], const, left=sq)
                self.product(second, self.h[3], const, left=sq)
                self.gate_word(jump, const, v[0])
                mask = self.measure(const)
                self.product_phase(top, self.h[5], mask, left=sq)
                self.product_phase(second, self.h[3], mask, left=sq)
            self.tag("forward filter" if self.h[2] is None else "reverse filter")
        return self.filter_taps(u, v, top, second, aux)

    def auxiliary(self, top, second, d, third):
        aux = self.alloc()
        sq = self.F.sq(self.m)
        self.product(top, third, aux, left=sq)
        self.product(second, d, aux, left=sq)
        return aux

    def advance(self, j, u, v, h):
        if j == 0:
            return self.initial(h, u)
        self.tag("fused moments")
        top, second, d, third = self.front(j, u, h)
        mh = self.measure(h[j])
        h[j] = None
        aux = self.auxiliary(top, second, d, third)
        # Defer the two dot-product masks and the quadratic coefficient's
        # measurement correction until the inverse pass regenerates them.
        md = self.measure(d)
        mt = self.measure(third)
        self.tag("forward filter")
        ma = self.update(u, v, top, second, aux)
        self.orient(u, v + [second], top)
        return v + [second, top], u, (mh, md, mt, ma)

    def tag_tail(self, j, u, h, out, offset, delta=None):
        """Uncompute the truncated correlation mu(x^(j+offset) U), omitting h[<=j]."""
        mask = self.measure(out)
        for i, b in enumerate(u):
            if j < j + offset + i <= 2 * j + 1:
                self.product_phase(b, h[j + offset + i], mask)
        if delta is not None:
            self.zvec(delta, mask)

    def back_correlations(self, j, u, h):
        count = min(2 if j >= self.t - 2 else 3, j + 1)
        ts = [self.alloc() for _ in range(count + 2)]
        # First count formal h entries and the last are zero-padded.
        # The remaining j+1 entries are h[j+1] ... h[2j+1].
        for a, b, c in factors(self.F, len(u), len(ts)):
            weights = c[count:-1]
            if any(weights):
                self.filter_product(u, h[j + 1 : 2 * j + 2], ts, a, weights, b)
        return list(reversed(ts[:count])), ts[-2], ts[-1]

    def recover(self, j, u, h, tails, d):
        self.add(d, tails[0])
        with ExitStack() as stack:
            rotations = []
            for i in reversed(range(len(tails) - 1)):
                flag = stack.enter_context(self.pivot([u[i]]))
                for row in (u, tails):
                    for x, y in zip(row[i], row[i + 1]):
                        self.cswap(flag, x, y)
                        rotations.append((flag, x, y))
            with self.reciprocal(u[0]) as inv:
                h[j] = self.alloc()
                self.product(tails[0], inv, h[j])
            for args in reversed(rotations):
                self.cswap(*args)
        for i, t in enumerate(tails):
            self.tag_tail(j, u, h, t, -i, d if i == 0 else None)

    def early_retreat(self, j, new, old, h, delayed):
        if j == 0:
            return self.restore_initial(new, old, h, delayed)
        self.tag("transposed moments")
        mh, md, mt, ma = delayed
        u, v = old, new[:-2]
        second, top = new[-2:]
        self.orient(u, v + [second], top)
        tails, f, third = self.back_correlations(j, u, h)
        self.zvec(third, mt)
        d = self.alloc()
        with self.reciprocal(top) as inv:
            self.add(inv, d)
        self.recover(j, u, h, tails, d)
        self.zvec(h[j], mh)
        self.zvec(d, md)
        aux = self.auxiliary(top, second, d, third)
        self.zvec(aux, ma)
        self.tag("reverse filter")
        recycle = j >= self.t - 3
        replay = j == self.t - 1
        if replay:
            self.tag_tail(j, u, h, f, 1)
        if recycle:
            mask = self.measure(d)
            for i, x in enumerate(u):
                self.product_phase(x, h[j + i], mask)
        mm = self.update(u, v, top, second, aux)
        sq = self.F.sq(self.m)
        self.product_phase(top, third, mm, left=sq)
        self.tag_tail(j, u, h, third, 2)
        if recycle:
            d = self.alloc()
            with self.reciprocal(top) as inv:
                self.add(inv, d)
        self.product_phase(second, d, mm, left=sq)
        self.tag("coefficient cleanup")
        if replay:
            f = self.alloc()
            for i, x in enumerate(u):
                self.product(x, h[j + 1 + i], f)
        self.product_phase(top, f, self.measure(second), left=sq)
        self.tag_tail(j, u, h, f, 1)
        mask = self.measure(top)
        with self.reciprocal(d) as inv:
            self.zvec(inv, mask)
        mask = self.measure(d)
        for i, x in enumerate(u):
            self.product_phase(x, h[j + i], mask)
        return u, v

    def retreat(self, j, new, old, h, delayed):
        if self.m != 12 or j < self.t - 4 or j < 3:
            return self.early_retreat(j, new, old, h, delayed)
        mh, md, mt, ma = delayed
        u, v = old, new[:-2]
        second, top = new[-2:]
        self.tag("late third moment")
        self.orient(u, v + [second], top)
        third = self.alloc()
        for i, word in enumerate(u[:-1]):
            self.product(word, h[j + 2 + i], third)
        self.zvec(third, mt)
        with self.reciprocal(top) as d:
            aux = self.auxiliary(top, second, d, third)
        self.zvec(aux, ma)
        if j == self.t - 1:
            self.tag_tail(j, u, h, third, 2)
        self.tag("late reverse filter")
        mm = self.update(u, v, top, second, aux)
        sq = self.F.sq(self.m)
        if j == self.t - 1:
            third = self.alloc()
            for i, word in enumerate(u[:-1]):
                self.product(word, h[j + 2 + i], third)
        self.product_phase(top, third, mm, left=sq)
        self.tag_tail(j, u, h, third, 2)
        self.tag("late recovery")
        # h[j] is deliberately absent during the update. Compute two
        # low recovery pivots and the first upper moment only afterwards.
        count = 2 if j >= self.t - 2 else 3
        ts = [self.alloc() for _ in range(count + 1)]
        for a, b, c in factors(self.F, len(u), len(ts)):
            weights = c[count:]
            if any(weights):
                self.filter_product(u, h[j + 1 : 2 * j + 2], ts, a, weights, b)
        tails, f = list(reversed(ts[:count])), ts[-1]
        with self.reciprocal(top) as d:
            self.product_phase(second, d, mm, left=sq)
            self.zvec(d, md)
        self.product_phase(top, f, self.measure(second), left=sq)
        self.tag_tail(j, u, h, f, 1)
        d = self.alloc()
        with self.reciprocal(top) as inv:
            self.add(inv, d)
        mask = self.measure(top)
        with self.reciprocal(d) as inv:
            self.zvec(inv, mask)
        self.recover(j, u, h, tails, d)
        self.zvec(h[j], mh)
        mask = self.measure(d)
        for i, word in enumerate(u):
            self.product_phase(word, h[j + i], mask)
        return u, v

    def triangular(self, u, words, undo=False):
        """In-place words <- U*words mod x^t, or its inverse.

        Descend on the upper block, inject the still original lower block,
        then descend on the lower block. The diagonal is always U(0).
        """
        self.tag("reverse evaluator" if undo else "shifted evaluator")
        with self.reciprocal(u[0]) as inv:
            a, b = (inv, u[0]) if undo else (u[0], inv)

            def block(start, stop):
                n = stop - start
                if n == 1:
                    old = words[start]
                    new = self.alloc()
                    self.product(old, a, new)
                    self.product_phase(new, b, self.measure(old))
                    words[start] = new
                    return
                mid = (start + stop) // 2
                first, second = (start, mid), (mid, stop)
                if not undo:
                    first, second = second, first
                block(*first)
                # For i in [mid,stop), add sum_{k=start}^{mid-1} U[i-k]*w[k].
                # The rank n-1 transposed tensor suffices.
                left_size, r = mid - start, stop - mid
                for x, y, z in factors(self.F, left_size, r):
                    self.filter_product(words[start:mid][::-1], u[1:n], words[mid:stop], x, z, y)
                block(*second)

            block(0, len(words))

    def fft3(self, a, b, c):
        # omega = 8 in the GF(4) subfield (u^2+u+1=0).
        self.add(c, b)
        self.add(a, c)
        self.linear(b, c, [self.F.mul(8, x) for x in basis(self.m)])
        self.add(b, a)
        self.add(c, b)
        return a, c, b

    def ifft3(self, y, z, w):
        self.add(z, w)
        self.add(w, y)
        self.linear(w, z, [self.F.mul(8, x) for x in basis(self.m)])
        self.add(y, z)
        self.add(z, w)

    @contextmanager
    def dft9(self, row, eta):
        """Fold powers modulo nine. The first nine words double as DFT space."""
        a = [None] * 9
        for i, q in row:
            if a[i % 9] is None:
                a[i % 9] = q
            else:
                self.add(q, a[i % 9])
        assert all(q is not None for q in a)
        for k in range(3):
            a[k::3] = self.fft3(*a[k::3])
        nets = []
        for i in [4, 5, 7, 8]:
            power = (i // 3) * (i % 3)
            z = lin(self.F.to_internal, self.F.exp[power * eta])
            a[i], edges = linear_network([self.F.mul(z, x) for x in basis(self.m)], a[i])
            self.network(edges)
            nets.append((i, edges))
        out = [None] * 9
        for k in range(3):
            out[k::3] = self.fft3(*a[3 * k : 3 * k + 3])
        yield out
        for k in range(3):
            self.ifft3(*out[k::3])
        for _, edges in reversed(nets):
            self.network(edges, rev=True)
        # Reconstruct the wire permutation at the output of the first fft3.
        orig = [None] * 9
        for i, q in row:
            if orig[i % 9] is None:
                orig[i % 9] = q
        for k in range(3):
            self.ifft3(orig[k], orig[k + 6], orig[k + 3])
        for i, q in reversed(row):
            if q != orig[i % 9]:
                self.add(q, orig[i % 9])

    def fast_search(self, u, v):
        eta = self.F.n // 9
        assert lin(self.F.to_internal, self.F.exp[eta * 3]) == 8
        scale = {}
        for stride in (1, 1 - eta):
            for i in range(1, len(u)):
                z = lin(self.F.to_internal, self.F.exp[(stride * i) % self.F.n])
                scale[stride, i] = [self.F.mul(z, x) for x in basis(self.m)]
        for j in range(eta):
            with (
                self.dft9(list(enumerate(u))[::2], eta) as even,
                self.dft9(list(enumerate(u))[1::2], eta) as odd,
                self.dft9(list(enumerate(v)), eta) as prev,
            ):
                for i in range(9):
                    self.phase_point(even[i], odd[i], prev[i], j + i * eta)
            stride = 1 if j < eta - 1 else 1 - eta
            for poly in (u, v):
                for i in range(1, len(poly)):
                    poly[i], net = linear_network(scale[stride, i], poly[i])
                    self.network(net)

    def streamed_phase(self, even, odd, value, j):
        base = self.bits
        mask = list(range(j * self.m, (j + 1) * self.m))
        self.tag("root flag")
        self.add(odd, even)
        with self.zero(even) as root:
            self.tag("masked Forney")
            scale = lin(self.F.to_internal, self.F.exp[(-2 * self.t * j) % self.F.n])
            scaled = self.const(scale)
            if self.m == 3:
                with self.reciprocal(odd, root) as inv:
                    self.product_phase(value, inv, mask, left=scaled, out=self.F.to_public)
            else:
                # The GF(64) inverse is masked at the GF(8) sublevel.
                # Project the final thirty rank-one products straight into
                # the classical phase. Only one projection qubit lives at once.
                with self.norm(odd) as norm, self.reciprocal(norm, root) as part:
                    self.add(odd[6:], odd[:6])
                    for k in (0, 6):
                        for x, y, z in self.F.tensor[6]:
                            with self.parity(odd[k : k + 6], x) as p, self.parity(part, y) as q:
                                (w,) = self.alloc(1)
                                self.ccx(p, q, w)
                                coeff = self.F.mul(scale, z << k)
                                for bit, unit in zip(value, basis(12)):
                                    m = lin(self.F.to_public, self.F.mul(coeff, unit))
                                    for pos in bits(m):
                                        self.mask_cz(bit, w, mask[pos])
                                (b,) = self.measure([w])
                                self.mask_cz(p, q, b)
                    self.add(odd[6:], odd[:6])
        self.add(odd, even)
        self.bits = base

    def phase_point(self, even, odd, value, j):
        if self.m != 12 or self.streamed:
            return self.streamed_phase(even, odd, value, j)
        base = self.bits
        mask = list(range(j * self.m, (j + 1) * self.m))
        self.tag("root flag")
        self.add(odd, even)
        with self.zero(even) as root:
            self.tag("masked Forney")
            scale = lin(self.F.to_internal, self.F.exp[(-2 * self.t * j) % self.F.n])
            word, net = linear_network(self.const(scale), value)
            self.network(net)
            with self.reciprocal(odd, root) as inv:
                self.product_phase(word, inv, mask, out=self.F.to_public)
            self.network(net, rev=True)
        self.add(odd, even)
        self.bits = base

    def small_search(self, u, y):
        for j in range(self.F.n):
            temp = [self.alloc() for _ in range(3)]
            contributions = []
            for row, is_evaluator in ((u, False), (y, True)):
                for k, word in enumerate(row):
                    target = temp[2 if is_evaluator else (k & 1)]
                    c = self.const(lin(self.F.to_internal, self.F.exp[(j * k) % self.F.n]))
                    contributions.append((word, target, c))
                    self.linear(word, target, c)
            self.phase_point(*temp, j)
            for args in reversed(contributions):
                self.linear(*args)
            for word in temp:
                self.release(word)

    def run(self):
        h = self.begin()
        u = [self.alloc()]
        self.x(u[0][0])
        v, masks = [], []
        for j in range(self.t):
            u, v, delayed = self.advance(j, u, v, h)
            masks.append(delayed)
        y = h[self.t :][::-1]
        self.triangular(u, y)
        if self.m == 12 and self.t >= 18:
            self.fast_search(u, y)
        else:
            self.small_search(u, y)
        self.triangular(u, y, undo=True)
        h[self.t :] = y[::-1]
        for j in reversed(range(self.t)):
            u, v = self.retreat(j, u, v, h, masks[j])
        self.x(u[0][0])
        self.release(u[0])
        self.finish(h)
