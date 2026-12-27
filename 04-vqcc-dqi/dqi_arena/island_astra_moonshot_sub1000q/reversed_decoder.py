# SPDX-License-Identifier: Apache-2.0
"""Transposed continuant product. Each local quotient matrix is symmetric."""
import field as f
from decode import Decoder


class TransposedDecoder(Decoder):
    def reciprocal_tail(self, s, inv0):
        """Stop the triangular factorization when at most five powers survive.

        For R of valuation ceil(n/6), (1+R)^-1 = sum_{j=0}^5 R^j modulo z^n.
        R^2 and R^4 are linear Frobenius maps. The other nontrivial powers
        have binary weight two and need just one bilinear layer each.
        """
        n = len(s)
        cut = (n+5)//6 if n > 12 else (n+3)//4
        sq = f.squared()
        fourth = tuple(f.apply(sq, v) for v in sq)
        for i in range(1, cut):
            with self.times(s[i], inv0) as c:
                for k in range(2*i+1, n):
                    self.product(c, s[k-i], s[k])
        # R^3. Read degrees >=3*cut before they can be overwritten by lower
        # products. The high reads write only to degrees >=5*cut, outside
        # the source range [cut, n-2*cut) for any subsequent product.
        for lo, hi in ((3*cut, n), (cut, 3*cut)):
            for j in range(cut, (n-lo+1)//2):
                with self.times(s[j], inv0) as c:
                    for k in range(lo, min(n-2*j, hi)):
                        self.product(c, s[k], s[2*j+k], left=sq)
        if 4*cut < n:
            for j in range(cut, (n-cut+3)//4):
                with self.times(s[j], inv0) as c:
                    for k in range(cut, n-4*j):
                        self.product(c, s[k], s[4*j+k], left=fourth)
            # s0^(-3) = s0 * inv0^4, with s0 temporarily a unit.
            cube = self.alloc()
            self.product(s[0], inv0, cube, right=fourth)
            for j in range(cut, (n+3)//4):
                self.product(s[j], cube, s[4*j], left=fourth)
            self.product_sign(s[0], inv0, self.measure(cube), right=fourth)
        # A quadratic target can itself be a source of a higher square.
        for j in reversed(range(cut, (n+1)//2)):
            self.product(s[j], inv0, s[2*j], left=sq)
        for i in reversed(range(1, cut)):
            self.product(s[i], inv0, s[2*i], left=f.squared())
            with self.times(s[i], inv0) as c:
                for k in range(2*i+1, n):
                    self.product(c, s[k-i], s[k])

    def sign_at(self, even, odd, evaluator, j):
        start = self.cls
        self.stage = 'root tests'
        self.xor(odd, even)
        with self.zero(even) as root:
            self.stage = 'inverse phase'
            with self.reciprocal(odd, root) as inv:
                self.product_sign(inv, evaluator, range(12*j, 12*j+12), out=f.public)
        self.xor(odd, even)
        self.cls = start

    def aggregate_reverse(self, u, v, p, q):
        self.update(u, v, p, q)
        if v:
            # The leading coefficient never vanishes. A zero quotient shifts
            # the previous nonzero leading term up one place instead.
            with self.reciprocal(u[-1]) as ia:
                q = self.rescale(q, u[-1], ia)
                self.product(p, u[-2], q)
                p = self.rescale(p, u[-1], ia)
        r = v + [q, p]
        flag = self.zero_copy(p)
        for x, y in zip(u, r[1:]):
            self.swap_if(flag, x, y)
        return r, u, flag

    def disaggregate_reverse(self, new, u, flag):
        for x, y in zip(u, new[1:]):
            self.swap_if(flag, x, y)
        p, q = new[-1], new[-2]
        self.drop_zero(p, flag)
        v = new[:-2]
        if v:
            with self.reciprocal(u[-1]) as ia:
                p = self.rescale(p, ia, u[-1])
                self.product(p, u[-2], q)
                q = self.rescale(q, ia, u[-1])
        self.update(u, v, p, q)
        return u, v, p, q

    def quotient_block(self, h, start, size, back):
        suffix = h[start:]
        reset = len(suffix) > 2*size
        count = 2*size - 2*int(reset)
        if reset and not back:
            self.reset_block(suffix, size-1, False)
        self.stage = 'short quotients'
        part = suffix[:count]
        self.scalar_steps(part, back)
        suffix[:count] = part
        if reset and back:
            self.reset_block(suffix, size-1, True)
        h[start:] = suffix

    def run(self, chunks, skip_search=False):
        assert sum(chunks)*2 == self.n
        h = self.start()
        pos = 0
        for size in chunks:
            self.quotient_block(h, pos, size, False)
            pos += 2*size
        self.stage = 'locator synthesis'
        x0 = self.alloc()
        self.flip(x0[:1])
        u, v, flags = [x0], [], []
        for i in reversed(range(0, self.n, 2)):
            u, v, z = self.aggregate_reverse(u, v, *h[i:i+2])
            flags.append(z)
        if not skip_search:
            self.search(u, v)
        self.stage = 'locator synthesis'
        for i in range(0, self.n, 2):
            u, v, p, q = self.disaggregate_reverse(u, v, flags.pop())
            h[i:i+2] = [p, q]
        self.flip(x0[:1])
        self.release(x0)
        for size in reversed(chunks):
            pos -= 2*size
            self.quotient_block(h, pos, size, True)
        self.finish(h)
