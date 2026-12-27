# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""A reversible continued-fraction DQI decoder with interpolation in the upper moment row."""

from contextlib import contextmanager, ExitStack
from field import Field, basis, lin
from filters import Filters, factors
from gates import Gates, linear_network
from interpolate import Interpolate


class Decoder(Interpolate, Filters, Gates):
    # The projective chart y=x/(1+x) puts position 0 at infinity.
    projective = True

    def __init__(self, m, t, emit):
        super().__init__(Field(m), emit, m * ((1 << m) - 1))
        self.t = t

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
        self.inv_into(h[0], top)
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
        self.inv_into(top, h[0])
        self.zvec(h[0], mask)
        self.del_inv_clean(h[0], top)
        return one, []

    def moment_slice(self, u, h, tgt, lead):
        """Transpose one convolution with virtual zeros at either end."""
        for a, b, c in factors(self.F, len(u), len(tgt)):
            weights = c[lead : lead + len(h)]
            if any(weights):
                self.filter_product(u, h, tgt, a, weights, b)

    def front(self, j, u, h):
        # A completed locator already annihilates every remaining moment.
        d, f, third = self.alloc(), self.alloc(), self.alloc()
        # Pad out-of-range moments with zero in the *filter*, so the top
        # coefficient joins the same transposed product as the others.
        self.moment_slice(u, h[j : 2 * j + 2], [d, f, third], 0)
        top = self.alloc()
        self.inv_into(d, top)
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
        self.inv_into(a, word)
        yield word
        self.del_inv_clean(a, word)

    def filter_taps(self, u, v, top, second, aux):
        j = len(v)
        narrow = j >= self.t - 9
        flag_ctx = self.pivot(u) if narrow else self.zero(u[-1])
        with flag_ctx as skip, ExitStack() as stack:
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
                raw = self.alloc()
                self.product(inv, aux, raw)
                tight = self.m == 12 and j >= self.t - 1
                if tight:
                    # Stream one selected bit at a time through the AND.
                    # The output occupies the just-freed input addresses.
                    r, measurements = [], []
                    for x in raw:
                        (y,) = self.alloc(1)
                        self.ccx(skip, x, y)
                        r.append(y)
                        measurements.extend(self.measure([x]))
                    self.product_phase(inv, aux, measurements)
                else:
                    r = self.alloc()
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
                m_r = self.measure(r)
                if tight:
                    raw = self.alloc()
                    self.product(inv, aux, raw)
                self.gate_word(skip, raw, m_r, True)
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
        if self.projective and j == self.t - 1:
            mh = None
        else:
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
        count = min(2 if j >= self.t - 4 else 3, j + 1)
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
            # At lower degrees there is room for a mux with free HMR cleanup.
            a, b = u[len(tails) - 1], tails[-1]
            compact = self.m == 12 and j >= self.t - 10
            rotations = []
            for i in reversed(range(len(tails) - 1)):
                if compact:
                    flag = stack.enter_context(self.pivot([u[i]]))
                    for row in (u, tails):
                        for x, y in zip(row[i], row[i + 1]):
                            self.cswap(flag, x, y)
                            rotations.append((flag, x, y))
                    a, b = u[i], tails[i]
                else:
                    flag = stack.enter_context(self.zero(u[i]))
                    a = stack.enter_context(self.select(flag, u[i], a))
                    b = stack.enter_context(self.select(flag, tails[i], b))
            with self.reciprocal(a) as inv:
                h[j] = self.alloc()
                self.product(b, inv, h[j])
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
        self.inv_into(top, d)
        self.recover(j, u, h, tails, d)
        self.zvec(h[j], mh)
        self.zvec(d, md)
        aux = self.auxiliary(top, second, d, third)
        self.zvec(aux, ma)
        self.tag("reverse filter")
        recycle = j >= self.t - 4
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
        self.del_inv_clean(d, top)
        mask = self.measure(d)
        for i, x in enumerate(u):
            self.product_phase(x, h[j + i], mask)
        return u, v

    def last_retreat(self, j, new, old, h, delayed):
        """The moment at j=t-1 survives, so all three correlations can
        be streamed together after the filter without a recovery pivot."""
        mh, md, mt, ma = delayed
        assert mh is None
        u, v = old, new[:-2]
        second, top = new[-2:]
        self.tag("endpoint")
        self.orient(u, v + [second], top)
        third = self.alloc()
        for i, word in enumerate(u[:-1]):
            self.product(word, h[j + 2 + i], third)
        self.zvec(third, mt)
        with self.reciprocal(top) as d:
            aux = self.auxiliary(top, second, d, third)
        self.zvec(aux, ma)
        self.tag_tail(j, u, h, third, 2)
        mm = self.update(u, v, top, second, aux)
        self.tag("endpoint cleanup")
        d, f, third = self.alloc(), self.alloc(), self.alloc()
        self.moment_slice(u, h[j : 2 * j + 2], [d, f, third], 0)
        sq = self.F.sq(self.m)
        self.product_phase(top, third, mm, left=sq)
        self.product_phase(second, d, mm, left=sq)
        self.tag_tail(j, u, h, third, 2)
        self.product_phase(top, f, self.measure(second), left=sq)
        self.tag_tail(j, u, h, f, 1)
        self.del_inv_clean(d, top)
        self.zvec(d, md)
        mask = self.measure(d)
        for i, word in enumerate(u):
            self.product_phase(word, h[j + i], mask)
        return u, v

    def retreat(self, j, new, old, h, delayed):
        if self.projective and j == self.t - 1:
            return self.last_retreat(j, new, old, h, delayed)
        if self.m != 12 or j < self.t - 3 or j < 3:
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
        count = 2 if j >= self.t - 4 else 3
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
        self.inv_into(top, d)
        self.del_inv_clean(d, top)
        self.recover(j, u, h, tails, d)
        self.zvec(h[j], mh)
        mask = self.measure(d)
        for i, word in enumerate(u):
            self.product_phase(word, h[j + i], mask)
        return u, v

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

    def chart(self, h):
        # Lucas' theorem factors the binary Pascal matrix into commuting
        # butterflies. In characteristic two the chart is an involution.
        n = len(h)
        stride = 1
        while stride < n:
            for i in range(n):
                if (n - 1 - i) & stride:
                    self.add(h[i + stride], h[i])
            stride <<= 1

    def run(self):
        h = self.begin()
        if self.projective:
            self.chart(h)
            # h[-1] includes the pole weight. Subtract the finite part
            # during the scan, using another classically controlled phase.
            self.linear(h[-1], list(range(self.m)), self.F.to_public, True)
        u = [self.alloc()]
        self.x(u[0][0])
        v, masks = [], []
        for j in range(self.t):
            u, v, delayed = self.advance(j, u, v, h)
            masks.append(delayed)
        start = self.t - int(self.projective)
        y = h[start : start + self.t][::-1]
        self.interpolate(u, y)
        h[start : start + self.t] = y[::-1]
        for j in reversed(range(self.t)):
            u, v = self.retreat(j, u, v, h, masks[j])
        self.x(u[0][0])
        self.release(u[0])
        if self.projective:
            self.chart(h)
        self.finish(h)
