# SPDX-License-Identifier: Apache-2.0
"""Optional full degree-three continuant for either syndrome chart.

This variant pays for both additional moments directly in the transposed
convolution. No second full-length filter is necessary. It is intentionally
distinct from the low-cost projectively preconditioned benchmark artifact.
"""

from contextlib import ExitStack, contextmanager
from decoder import Decoder


class CubicDecoder(Decoder):
    @contextmanager
    def dot(self, pairs, bias=None):
        target = self.alloc()
        if bias is not None:
            self.add(bias, target)
        for x, y in pairs:
            self.product(x, y, target)
        yield target
        mask = self.measure(target)
        if bias is not None:
            self.zvec(bias, mask)
        for x, y in pairs:
            self.product_phase(x, y, mask)

    @contextmanager
    def gated(self, flag, word):
        result = self.alloc()
        self.gate_word(flag, word, result)
        yield result
        self.gate_word(flag, word, self.measure(result), True)

    def filter4(self, u, v, t, s, w, z):
        """One CRT convolution with two, three or four active taps."""
        j = len(v)
        with ExitStack() as stack:
            use = stack.enter_context
            first = use(self.pivot(u))
            a0 = use(self.select(first, u[-1], u[-2]))
            b0 = use(self.select(first, u[-2], u[-3]))
            both = use(self.pivot([a0]))
            a = use(self.select(both, a0, u[-3]))
            b = use(self.select(both, b0, u[-4]))
            c = use(self.select(both, u[-4], u[-5] if j >= 4 else None))
            ia = use(self.reciprocal(a))
            p = use(self.dot([(t, ia)]))
            qnum = use(self.dot([(p, b)], s))
            q = use(self.dot([(qnum, ia)]))
            # Stack cleanup runs after the dependent quotient was erased.
            # Only the bias requires a delayed phase correction.
            masks = []

            def augment(word, pairs):
                for x, y in pairs:
                    self.product(x, y, word)

                def clear():
                    mask = self.measure(word)
                    for x, y in pairs:
                        self.product_phase(x, y, mask)
                    masks.append(mask)

                stack.callback(clear)

            augment(w, [(p, c), (q, b)])
            raw_r = use(self.dot([(w, ia)]))
            augment(z, [(q, c), (raw_r, b)] + ([(p, u[-6])] if j >= 5 else []))
            raw_l = use(self.dot([(z, ia)]))
            r = use(self.gated(first, raw_r))
            fourth_tap = use(self.gated(both, raw_l))

            # [q,p,0,0] -> [r,q,p,0] -> [fourth_tap,r,q,p] on delayed steps.
            ops = [
                (first, q, r),
                (first, p, r),
                (both, q, fourth_tap),
                (both, p, fourth_tap),
                (both, r, fourth_tap),
            ]
            for ctrl, x, y in ops:
                self.swap_if(ctrl, x, y)
            self.convolution(u, [q, p, r, fourth_tap], v)
            for ctrl, x, y in reversed(ops):
                self.swap_if(ctrl, x, y)
        return masks[::-1]

    def advance(self, j, u, v, h):
        if j < 3:
            return super().advance(j, u, v, h)
        self.tag("four moment slice")
        d, f, g, k = [self.alloc() for _ in range(4)]
        self.moment_slice(u, h[j : 2 * j + 2], [d, f, g, k], 0)
        t, s = self.alloc(), self.alloc()
        self.inv_into(d, t)
        self.product(t, f, s, left=self.F.sq(self.m))
        if self.projective and j == self.t - 1:
            mh = None
        else:
            mh = self.measure(h[j])
            h[j] = None
        w = self.auxiliary(t, s, d, g)
        z = self.auxiliary(t, s, f, k)
        masks = [self.measure(x) for x in (d, f, g, k)]
        self.tag("four tap filter")
        mw, mz = self.filter4(u, v, t, s, w, z)
        self.orient(u, v + [s], t)
        return v + [s, t], u, (mh, masks, mw, mz)

    def retreat(self, j, new, old, h, delayed):
        if j < 3:
            return super().retreat(j, new, old, h, delayed)
        self.tag("four moment recovery")
        u, v = old, new[:-2]
        s, t = new[-2:]
        self.orient(u, v + [s], t)
        mh, masks, mw, mz = delayed
        if mh is None:
            d, f, g, k = [self.alloc() for _ in range(4)]
            self.moment_slice(u, h[j : 2 * j + 2], [d, f, g, k], 0)
        else:
            parts = [self.alloc() for _ in range(6)]
            self.moment_slice(u, h[j + 1 : 2 * j + 2], parts, 3)
            f, g, k = parts[3:]
            d = self.alloc()
            self.inv_into(t, d)
            self.recover(j, u, h, parts[:3][::-1], d)
            self.zvec(h[j], mh)
        for x, mask in zip((d, f, g, k), masks, strict=True):
            self.zvec(x, mask)
        self.tag("inverse four tap filter")
        w = self.auxiliary(t, s, d, g)
        z = self.auxiliary(t, s, f, k)
        self.zvec(w, mw)
        self.zvec(z, mz)
        rw, rz = self.filter4(u, v, t, s, w, z)
        sq = self.F.sq(self.m)
        for mask, third, first in [(rw, g, d), (rz, k, f)]:
            self.product_phase(t, third, mask, left=sq)
            self.product_phase(s, first, mask, left=sq)
        self.tag_tail(j, u, h, g, 2)
        self.tag_tail(j, u, h, k, 3)
        self.product_phase(t, f, self.measure(s), left=sq)
        self.tag_tail(j, u, h, f, 1)
        self.del_inv_clean(d, t)
        mask = self.measure(d)
        for i, x in enumerate(u):
            self.product_phase(x, h[j + i], mask)
        return u, v
