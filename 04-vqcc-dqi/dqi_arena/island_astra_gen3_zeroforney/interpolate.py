# SPDX-License-Identifier: Apache-2.0
"""In-place even/odd Euclidean interpolation for the DQI phase.

The input locator is ascending. The reciprocal polynomial and all reduced
rows in the Laurent solver are descending. A pair of RHS symbols travels with each scalar
Euclidean pivot, one for each parity of the original polynomial.
"""

from contextlib import contextmanager, nullcontext
from field import lin
from gates import linear_network


class Interpolate:
    def swap_if(self, bit, a, b):
        for x, y in zip(a, b, strict=True):
            self.cswap(bit, x, y)

    def rescale(self, x, a, b):
        """Overwrite x by x*a. b is the reciprocal of a."""
        t = self.alloc()
        self.product(x, a, t)
        self.product_phase(t, b, self.measure(x))
        return t

    def scale_if(self, control, x, a, b):
        # If control, t <- x*a and swap. The measured temporary is
        # restored by multiplying the new x by b on the same branch.
        t = self.alloc()
        self.product(x, a, t)
        self.swap_if(control, x, t)
        mask = self.measure(t)
        with self.select(control, a, b) as factor:
            self.product_phase(x, factor, mask)

    @contextmanager
    def saved_zero(self, w):
        (flag,) = self.alloc(1)
        with self.zero(w) as z:
            self.cx(z, flag)
        yield flag
        with self.zero(w) as z:
            self.cx(z, flag)
        self.release([flag])

    def shear(self, u, h, back):
        """Apply the triangular series multiplier with implicit unit constant."""
        if len(h) <= 1:
            return
        k = len(h) // 2
        a, b = h[:k], h[k:]
        self.shear(u, a if back else b, back)
        self.correlations(a[::-1], u[1 : len(h)], b)
        self.shear(u, b if back else a, back)

    def normalize(self, u, back):
        self.tag("normalize")
        with self.zero(u[0]) as z:
            self.cx(z, u[0][0])
            with self.reciprocal(u[0]) as inv:
                a, b = (u[0], inv) if back else (inv, u[0])
                for i in range(1, len(u)):
                    u[i] = self.rescale(u[i], a, b)
            self.cx(z, u[0][0])

    def step(self, f, g, rows, prior, back):
        # Descending polynomial convention for this recursive elimination.
        m = len(g)
        j = len(rows[0]) - m
        assert m >= 1 and len(f) == m + 1

        def permute(gap, rotate):
            if gap is not None:
                for i in range(m - 1) if rotate else reversed(range(m - 1)):
                    self.swap_if(gap, g[i], g[i + 1])

        def cross(ia):
            # f[0], f[1] are now the two quotient coefficients.
            if m > 1:
                self.convolution(g[1:][::-1], [f[1], f[0] if j else ia], f[2:][::-1])

        def forward_div(ia):
            self.tag("stored Euclidean quotient")
            if j:
                f[0] = self.rescale(f[0], ia, g[0])
            self.product(f[0] if j else ia, g[1], f[1])
            f[1] = self.rescale(f[1], ia, g[0])
            cross(ia)

        def backward_div(ia):
            self.tag("stored Euclidean quotient")
            cross(ia)
            f[1] = self.rescale(f[1], g[0], ia)
            self.product(f[0] if j else ia, g[1], f[1])
            if j:
                f[0] = self.rescale(f[0], g[0], ia)

        def rhs(ia):
            self.tag("two residue lanes")
            for row in rows:
                if not back:
                    row[j] = self.rescale(row[j], ia, g[0])
                for a, b in zip(g[1:], row[j + 1 :], strict=True):
                    self.product(a, row[j], b)
                if back:
                    row[j] = self.rescale(row[j], g[0], ia)

        def project(ia):
            self.tag("Laurent projection")
            if m < 2:
                return
            for row in rows:
                t = self.alloc()
                for a, b in zip(g[1:], row[j + 1 :], strict=True):
                    self.product(a, b, t)
                self.product(t, ia, row[j])
                mask = self.measure(t)
                for a, b in zip(g[1:], row[j + 1 :], strict=True):
                    self.product_phase(a, b, mask)

        def high():
            # When the preceding division was partial, our nominal f[0]
            # is zero, and prior[1]=old_f[0]/g[0] supplies the first factor.
            if not j:
                return
            self.tag("Laurent scale")
            if prior is not None:
                flag, p, q = prior
                if p is None:
                    self.cx(flag, f[0][0])
                else:
                    self.gate_word(flag, p, f[0])
            with self.reciprocal(f[0]) as inv:
                a, b = (f[0], inv) if back else (inv, f[0])
                for row in rows:
                    row[j] = self.rescale(row[j], a, b)
            if prior is not None:
                if p is None:
                    self.cx(flag, f[0][0])
                else:
                    self.gate_word(flag, p, f[0])

        def adjust():
            if prior is None:
                return
            # The correction for the delayed coefficient is q/p,
            # since q=(old_f[1]+p*g[1])/g[0]. The current symbol
            # has already been divided by p on the gap branch.
            self.tag("gap correction")
            flag, p, q = prior
            t = self.alloc()
            self.gate_word(flag, q, t)
            if p is None:
                # The root node has implicit leading coefficient one.
                # Here 1/p=g[0] on the partial-division branch.
                w = self.alloc()
                self.product(t, g[0], w)
                for row in rows:
                    self.product(w, row[j], row[j - 1])
                self.product_phase(t, g[0], self.measure(w))
            else:
                for row in rows:
                    self.product(t, row[j], row[j - 1])
            self.gate_word(flag, q, self.measure(t), True)

        def extra(ia):
            self.tag("gap scale")
            if prior is not None and prior[1] is not None:
                a, b = (g[0], ia) if back else (ia, g[0])
                for row in rows:
                    self.scale_if(prior[0], row[j], a, b)

        def order():
            self.tag("gap correction")
            if prior is not None:
                for row in rows:
                    self.swap_if(prior[0], row[j], row[j - 1])

        self.tag("Euclidean pivots")

        with self.saved_zero(g[0]) if m > 1 else nullcontext(None) as gap:
            permute(gap, True)
            with self.saved_zero(g[0]) as pad:
                self.cx(pad, g[0][0])
                with self.reciprocal(g[0]) as ia:
                    if back:
                        project(ia)
                        extra(ia)
                    else:
                        rhs(ia)
                        if m > 1:
                            forward_div(ia)
                if back:
                    adjust()
                    high()
                    order()
                    if m > 1:
                        with self.reciprocal(g[0]) as ia:
                            forward_div(ia)
                if m > 1:
                    self.tag("Euclidean pivots")
                    permute(gap, False)
                    for a, b in zip(g[1:], f[2:], strict=True):
                        self.swap_if(gap, a, b)
                    sub = f[2:]
                    self.step(g, sub, rows, (gap, f[0] if j else None, f[1]), back)
                    f[2:] = sub
                    self.tag("Euclidean pivots")
                    for a, b in zip(g[1:], f[2:], strict=True):
                        self.swap_if(gap, a, b)
                    permute(gap, True)
                if not back:
                    if m > 1:
                        with self.reciprocal(g[0]) as ia:
                            backward_div(ia)
                    order()
                    high()
                    adjust()
                with self.reciprocal(g[0]) as ia:
                    if back:
                        if m > 1:
                            backward_div(ia)
                        rhs(ia)
                    else:
                        extra(ia)
                        project(ia)
                self.tag("Euclidean pivots")
                self.cx(pad, g[0][0])
            permute(gap, False)

    def transform(self, u, y, back):
        # G=U_even, A=U_odd in descending order. Laurent coefficients
        # in the recursive kernel are returned in reverse storage order.
        def first():
            self.tag("numerator")
            if not back:
                self.shear(u, y, False)
            for a, b in zip(u[2::2], y[2::2], strict=True):
                self.product(a, y[0], b)
            if back:
                self.shear(u, y, True)

        def finish():
            self.tag("Lagrange lift")
            if back:
                self.shear(u, y, True)
            for a, b in zip(u[2::2], y[-3::-2], strict=True):
                self.product(a, b, y[-1])
            if not back:
                self.shear(u, y, False)

        if back:
            finish()
            y[:] = y[-1:] + y[:-1]
        else:
            first()
        rows = [y[1::2], y[2::2]]
        if back:
            rows = [r[::-1] for r in rows]
        f, g = u[::2], u[3::2]
        self.tag("parity split")
        for a, b in zip(f[1:], g, strict=True):
            self.product(u[1], a, b)
        self.step(f, g, rows, None, back)
        self.tag("parity split")
        for a, b in zip(f[1:], g, strict=True):
            self.product(u[1], a, b)
        u[::2], u[3::2] = f, g
        if not back:
            rows = [r[::-1] for r in rows]
        y[1::2], y[2::2] = rows
        if back:
            first()
        else:
            y[:] = y[1:] + y[:1]
            finish()

    def phase_point(self, locator, value, j):
        self.tag("zero Forney")
        base = self.bits
        mask = list(range(j * self.m, (j + 1) * self.m))
        scale = lin(self.F.to_internal, self.F.exp[(-(3 * self.t - 1) * j) % self.F.n])
        cols = [lin(self.F.to_public, k) for k in self.const(scale)]
        word, net = linear_network(cols, value)
        self.network(net)
        with self.zero(locator) as root:
            self.gate_word(root, word, mask, erase=True)
        self.network(net, rev=True)
        self.bits = base

    def phase_sweep(self, u, e):
        eta = self.F.n // 9 if self.m == 12 and len(e) >= 9 else self.F.n
        n = self.F.n // eta
        for j in range(eta):
            if n == 9:
                with (
                    self.dft9(list(enumerate(u)), eta) as loc,
                    self.dft9(list(enumerate(e)), eta) as val,
                ):
                    for i in range(9):
                        self.phase_point(loc[i], val[i], j + i * eta)
            else:
                for p in (u, e):
                    for word in p[1:]:
                        self.add(word, p[0])
                self.phase_point(u[0], e[0], j)
                for p in (u, e):
                    for word in p[1:]:
                        self.add(word, p[0])
            stride = 1 if j < eta - 1 else 1 - eta
            for poly in (u, e):
                for i in range(1, len(poly)):
                    c = lin(self.F.to_internal, self.F.exp[(stride * i) % self.F.n])
                    poly[i], net = linear_network(self.const(c), poly[i])
                    self.network(net)

    def interpolate(self, u, y):
        self.normalize(u, False)
        self.transform(u, y, False)
        scale = u[0]
        u[0] = self.alloc()
        self.x(u[0][0])
        self.phase_sweep(u, y)
        self.x(u[0][0])
        self.release(u[0])
        u[0] = scale
        self.transform(u, y, True)
        self.normalize(u, True)
