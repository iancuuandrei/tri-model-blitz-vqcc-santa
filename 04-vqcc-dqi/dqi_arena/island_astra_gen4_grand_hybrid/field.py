# SPDX-License-Identifier: Apache-2.0
# Gen 4 revision of the local DQI arena source. See NOTICE for changes.
"""Binary field arithmetic and bilinear decompositions, independent of kickmix."""

from functools import cache


def bits(x):
    while x:
        lsb = x & -x
        yield lsb.bit_length() - 1
        x ^= lsb


def xor(seq):
    ret = 0
    for v in seq:
        ret ^= v
    return ret


def lin(cols, x):
    return xor(cols[k] for k in bits(x))


def rows(cols, m):
    return [sum(((c >> i) & 1) << j for j, c in enumerate(cols)) for i in range(m)]


def inverse(cols):
    """Inverse of a nonsingular F2-linear map in column format."""
    n = len(cols)
    a = [c | (1 << (i + n)) for i, c in enumerate(cols)]
    for i in range(n):
        k = next(k for k in range(i, n) if a[k] >> i & 1)
        a[i], a[k] = a[k], a[i]
        for j in range(n):
            if j != i and a[j] >> i & 1:
                a[j] ^= a[i]
    return [v >> n for v in a]


def basis(n):
    return [1 << i for i in range(n)]


class Field:
    """The public polynomial basis and a quadratic tower with identical GF(8) base.

    For b=12 the internal word is a + b u + (c + d u) z, with a,b,c,d
    in GF(8)=F2[t]/(t^3+t+1), u^2+u=1 and z^2+z=u.
    """

    def __init__(self, m=12):
        self.m = m
        self.n = (1 << m) - 1
        self.mod = {3: 0xB, 4: 0x13, 6: 0x43, 12: 0x1053}[m]
        self.exp = [1]
        for _ in range(self.n):
            k = self.exp[-1] << 1
            self.exp.append(k if k <= self.n else k ^ self.mod)
        assert self.exp[-1] == 1 and len(set(self.exp[:-1])) == self.n
        self.log = {v: i for i, v in enumerate(self.exp[:-1])}
        if m == 4:
            # Degree four is the scaled [15,9,7] gate test. Use the public
            # polynomial basis, with a transparent schoolbook tensor.
            self.to_public = self.to_internal = basis(4)
            self.tensor = {4: [(i, j, self.mul(i, j)) for i in basis(4) for j in basis(4)]}
            return
        t = next(v for v in self.exp if self.ext(self.ext(v, v), v) == v ^ 1)
        self.to_public = [1, t, self.ext(t, t)]
        if m > 3:
            u = self.exp[self.n // 3]
            self.to_public += [self.ext(x, u) for x in self.to_public]
        if m > 6:
            z = next(v for v in self.exp if self.ext(v, v) == v ^ u)
            self.to_public += [self.ext(x, z) for x in self.to_public]
        self.to_internal = inverse(self.to_public)
        self.tensor = {3: self.base_tensor()}
        if m >= 6:
            self.tensor[6] = self.toom()
        if m >= 12:
            from crt import crt42

            self.tensor[12] = crt42(self)
        for d, ts in self.tensor.items():
            for a in basis(d):
                for b in basis(d):
                    assert self.mul(a, b) == xor(c for x, y, c in ts if x & a and y & b)

    def ext(self, a, b):
        if not (a and b):
            return 0
        return self.exp[(self.log[a] + self.log[b]) % self.n]

    @cache
    def mul(self, a, b):
        return lin(self.to_internal, self.ext(lin(self.to_public, a), lin(self.to_public, b)))

    @cache
    def inv(self, a):
        if not a:
            return 0
        return lin(self.to_internal, self.exp[self.n - self.log[lin(self.to_public, a)]])

    @cache
    def sq(self, d):
        return [self.mul(x, x) for x in basis(d)]

    def base_tensor(self):
        # Three diagonal products and one polarization per pair.
        ts = []
        for i in basis(3):
            ts.append((i, i, self.mul(i, 7)))
            for j in basis(3):
                if i < j:
                    ts.append((i ^ j, i ^ j, self.mul(i, j)))
        return ts

    def toom(self):
        # Degree-two polynomials over GF(4) evaluated at 0,1,u,1+u,infinity.
        # Interpolate degree four in a formal variable before reducing at t.
        eval_cols = []
        for k in range(5):
            for coeff in [1, 8]:
                col = 0
                for j, a in enumerate([0, 1, 8, 9, None]):
                    v = coeff
                    if a is None:
                        if k != 4:
                            v = 0
                    else:
                        for _ in range(k):
                            v = self.mul(v, a)
                    col |= ((v & 1) | ((v >> 2) & 2)) << (2 * j)
                eval_cols.append(col)
        red = [1, 8, 2, 16, 4, 32, 3, 24, 6, 48]  # t^3=t+1, t^4=t^2+t
        weights = [lin(red, x) for x in inverse(eval_cols)]
        mask = rows(eval_cols[:6:2] + eval_cols[1:6:2], 10)
        mask[8:] = [4, 32]  # inputs have degree two, not four
        result = []
        for k in range(0, 10, 2):
            a, b = mask[k : k + 2]
            c, d = weights[k : k + 2]
            result.extend([(a, a, c ^ d), (b, b, c), (a ^ b, a ^ b, d)])
        return result
