# SPDX-License-Identifier: Apache-2.0
"""GF(4096) with a quadratic tower internally and Kickmix's polynomial basis at the boundary."""
from functools import cache
from operator import xor
from functools import reduce


def ones(n):
    while n:
        b = n & -n
        yield b.bit_length() - 1
        n -= b


def unit(d):
    return tuple(1 << i for i in range(d))


def fold(items):
    return reduce(xor, items, 0)


def apply(cols, x):
    return fold(cols[i] for i in ones(x))


def transpose(cols, n):
    return tuple(sum(((v >> i) & 1) << j for j, v in enumerate(cols)) for i in range(n))


def invert(cols):
    n = len(cols)
    a = [v | (b << n) for v, b in zip(cols, unit(n))]
    for j in range(n):
        k = next(k for k in range(j, n) if (a[k] >> j) & 1)
        a[j], a[k] = a[k], a[j]
        for k in range(n):
            if k != j and a[k] >> j & 1:
                a[k] ^= a[j]
    return tuple(v >> n for v in a)


def raw(a, b):
    c = 0
    while b:
        if b & 1:
            c ^= a
        a = (a << 1) ^ (0x1053 if a & 2048 else 0)
        b >>= 1
    return c


def powers(a, n, multiply=raw):
    x = 1
    for _ in range(n):
        yield x
        x = multiply(x, a)


exp = tuple(powers(2, 4095))
assert len(set(exp)) == 4095
t = next(x for x in exp if raw(raw(x, x), x) == (x ^ 1))
u = exp[1365]
w = next(x for x in exp if raw(x, x) == (x ^ u))
public = tuple(raw(raw(x, y), z) for x in (1, w) for y in (1, u) for z in (1, t, raw(t, t)))
internal = invert(public)
antilog = tuple(apply(internal, a) for a in exp)
log = {x: j for j, x in enumerate(antilog)}


def mul(a, b):
    return antilog[(log[a] + log[b]) % 4095] if a and b else 0


def inv(a):
    return antilog[-log[a]] if a else 0


@cache
def const(k, d=12):
    return tuple(mul(k, a) for a in unit(d))


@cache
def squared(d=12):
    return tuple(mul(a, a) for a in unit(d))


def crt(s):
    """Degree s-1 over F4. Invert the evaluation matrix to derive every output mask."""
    # F4 = {0, 1, u, u+1}. Quotient places are monic quadratics with no linear factor.
    f4 = (0, 1, 8, 9)
    places = [(a,) for a in f4] + [()] + [
        (c, b) for b in f4 for c in f4 if all(mul(a, a ^ b) != c for a in f4)
    ][:s-3]
    x = 2 if s == 3 else apply(internal, 2)
    radix = tuple(powers(x, 2*s-1, mul))
    red = tuple(mul(a, b) for a in radix for b in (1, 8))

    def images(deg):
        vectors = []
        for j in range(deg+1):
            values = []
            for p in places:
                if not p:
                    values.append(int(j == deg))
                elif len(p) == 1:
                    values.append(tuple(powers(p[0], j+1, mul))[-1])
                else:
                    a, b = 1, 0
                    for _ in range(j):
                        a, b = mul(b, p[0]), a ^ mul(b, p[1])
                    values.extend((a, b))
            for scale in (1, 8):
                vectors.append(sum(f4.index(mul(scale, a)) << (2*i) for i, a in enumerate(values)))
        return tuple(vectors)

    source = invert(red[:2*s])
    mat = images(s-1)
    inp = transpose(tuple(apply(mat, v) for v in source), 4*s-2)
    out = tuple(apply(red, v) for v in invert(images(2*s-2)))
    pos = 0
    terms = []
    for p in places:
        def add(bits, lo, hi=0):
            outputs = []
            for a in (1, 8):
                y = apply(out[pos:pos+2], f4.index(mul(a, lo)))
                if hi:
                    y ^= apply(out[pos+2:pos+4], f4.index(mul(a, hi)))
                outputs.append(y)
            a, b = bits
            c, d = outputs
            terms.extend(((a, c ^ d), (b, c), (a ^ b, d)))
        first = inp[pos:pos+2]
        if len(p) == 2:
            second = inp[pos+2:pos+4]
            add(first, 1, 1)
            add(second, p[0], p[1] ^ 1)
            add(tuple(map(xor, first, second)), 0, 1)
            pos += 4
        else:
            add(first, 1)
            pos += 2
    return tuple(terms)


terms = {3: tuple([(a, mul(a, 7)) for a in unit(3)] +
                  [(a ^ b, mul(a, b)) for a in unit(3) for b in unit(3) if a < b]),
         6: crt(3), 12: crt(6)}
for d, tensor in terms.items():
    assert len(tensor) == {3: 6, 6: 15, 12: 42}[d]
    for a in unit(d):
        for b in unit(d):
            assert fold(w for r, w in tensor if r & a and r & b) == mul(a, b)
