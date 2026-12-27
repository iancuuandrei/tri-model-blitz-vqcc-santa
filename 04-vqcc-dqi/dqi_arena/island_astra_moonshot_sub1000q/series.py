# SPDX-License-Identifier: Apache-2.0
"""In-place Laurent-series to continued-fraction conversion in characteristic two."""
from contextlib import contextmanager
import field as f


class Series:
    def zero_copy(self, word):
        x, = self.alloc(1)
        with self.zero(word) as flag:
            self.cx(flag, x)
        return x

    def drop_zero(self, word, x):
        with self.zero(word) as flag:
            self.phase([flag], self.measure([x]))

    @contextmanager
    def unit_inverse(self, a):
        # Extend multiplication by a field element to a permutation even for zero.
        # Keep a unchanged for the caller.
        z = self.zero_copy(a)
        with self.reciprocal(a) as inv:
            self.cx(z, inv[0])
            self.cx(z, a[0])
            yield inv
            self.cx(z, a[0])
            self.cx(z, inv[0])
        self.drop_zero(a, z)

    @contextmanager
    def nonzero(self, a):
        with self.zero(a) as z:
            self.cx(z, a[0])
            yield z
            self.cx(z, a[0])

    def rescale(self, x, a, back, square=False):
        y = self.alloc()
        k = f.squared() if square else None
        self.product(x, a, y, right=k)
        self.product_sign(y, back, self.measure(x), right=k)
        return y

    def invert_word(self, x):
        y = self.alloc()
        with self.reciprocal(x) as tmp:
            self.xor(tmp, y)
        with self.reciprocal(y) as tmp:
            self.phase(tmp, self.measure(x))
        return y

    @contextmanager
    def times(self, a, b, square=False):
        y = self.alloc()
        k = f.squared() if square else None
        self.product(a, b, y, right=k)
        yield y
        self.product_sign(a, b, self.measure(y), right=k)

    def reciprocal_tail(self, s, inv0):
        """Map s to s[0]^2/s retaining its first two words. inv0=1/s[0].

        Factor s/s[0] from low to high by peeling off 1+c_i z^i.
        The final tail squares to 1 in the truncated ring. Accumulate inverses
        of the factors in reverse order. s[0] may be a temporary nonzero pivot.
        """
        n = len(s)
        # Each low factor triggers a triangular shear. The matching inverse
        # operations on coefficients >=3i are required in both passes.
        for forward in (True, False):
            for i in (range(1, (n+1)//2) if forward else reversed(range(1, (n+1)//2))):
                # If 3i >= n the two copies of every off-diagonal update
                # cancel. Only c_i*s_i remains. For smaller i the same
                # cancellation works when k+i >= n and k-i < 2i.
                if 3*i >= n:
                    if not forward:
                        self.product(s[i], inv0, s[2*i], left=f.squared())
                    continue
                with self.times(s[i], inv0) as c:
                    start = 2*i + int(forward)
                    # In the outgoing product the self term c_i*s_i is
                    # s_i^2/s_0. It is not a two-copy quantum input.
                    for k in range(start, n):
                        if n-i <= k < 3*i:
                            continue
                        if k == 2*i:
                            self.product(s[i], inv0, s[k], left=f.squared())
                        else:
                            self.product(c, s[k-i], s[k])

    def invert_series(self, h):
        """Replace the whole series by its reciprocal, using a unit at a zero pivot."""
        with self.unit_inverse(h[0]) as inv0:
            self.reciprocal_tail(h, inv0)
            for i in range(1, len(h)):
                h[i] = self.rescale(h[i], inv0, h[0], True)
        h[0] = self.invert_word(h[0])

    def scalar_steps(self, h, back=False):
        # Quotients in consecutive pairs. Re-entering in reverse order restores h.
        for i in (reversed(range(0, len(h), 2)) if back else range(0, len(h), 2)):
            part = h[i:]
            self.invert_series(part)
            h[i:] = part

    def reset_block(self, h, k, back):
        """Overwrite h[2k:] with the next quotient and the residual moments.

        Let v,w be reversed continuants of degrees k,k-1. Set
        B_i = sum_l v_l h_(2k+i-l), C_i = sum_l w_l h_(2k-2+i-l).
        Then v C + x^2 w B = 1. The next tail is drop_2(C/B),
        obtained as drop_2((1/B + x^2 w)/v).
        """
        self.stage = 'local recurrence'
        u, v, log = self.local_forward(h, k)
        row, prev = u[::-1], v[::-1]
        # A terminated prefix has its locator left-padded by zeros.
        # Move the first nonzero coefficient to the front for division.
        shifts = []
        for i in range(k):
            low = self.zero_copy(row[0])
            shifts.append(low)
            for j in range(k):
                self.swap_if(low, row[j], row[j+1])
        a = row[0]
        self.stage = 'tail filters'
        data = h[2*k:]
        n = len(data)
        def shear(first, direction):
            if not first:
                halted = self.zero_copy(data[0])
            with self.reciprocal(a) as ia:
                for i in (range(n) if direction else reversed(range(n))):
                    z = self.alloc()
                    terms = []
                    if first:
                        for j in range(1, k+1):
                            terms.append((row[j], h[2*k+i-j] if i<j else data[i-j]))
                    else:
                        for j in range(1, min(i, k)+1):
                            terms.append((row[j], data[i-j]))
                        if 2 <= i < k+2:
                            self.xor(prev[i-2], z)
                            for b, c in zip(prev[i-2], z):
                                self.ccx(halted, b, c)
                    for x, y in terms:
                        self.product(x, y, z)
                    self.product(z, ia, data[i])
                    mask = self.measure(z)
                    for x, y in terms:
                        self.product_sign(x, y, mask)
                    if not first and 2 <= i < k+2:
                        self.phase(prev[i-2], mask)
                        for b, c in zip(prev[i-2], mask):
                            self.cphase(halted, b, c)
            if not first:
                self.drop_zero(data[0], halted)
        def scale():
            with self.reciprocal(a) as ia:
                for i in range(n):
                    data[i] = self.rescale(data[i], a if back else ia, ia if back else a, True)
        if back:
            shear(False, False)
            scale()
        else:
            shear(True, False)
        self.stage = 'series reciprocal'
        self.invert_series(data)
        self.stage = 'tail filters'
        if back:
            shear(True, True)
        else:
            scale()
            shear(False, True)
        h[2*k:] = data
        self.stage = 'local recurrence'
        for low in reversed(shifts):
            for j in reversed(range(k)):
                self.swap_if(low, row[j], row[j+1])
            self.drop_zero(row[0], low)
        self.local_backward(h, u, v, log)
