# SPDX-License-Identifier: Apache-2.0
"""Generate GF(4096) arithmetic from the public polynomial, without tables on disk."""
from functools import cache
from operator import xor
from functools import reduce


@cache
def bits(x):
    return tuple(i for i in range(x.bit_length()) if x >> i & 1)


@cache
def unit(n):
    return tuple(1 << i for i in range(n))


def total(xs):
    return reduce(xor, xs, 0)


def apply(cols, x):
    return total(cols[i] for i in bits(x))


def transpose(cols, width):
    return tuple(sum((c >> j & 1) << i for i, c in enumerate(cols)) for j in range(width))


def inverse(cols):
    n = len(cols)
    work = [v | 1 << (i+n) for i, v in enumerate(cols)]
    for i in range(n):
        pos = next(p for p in range(i,n) if work[p] >> i & 1)
        work[pos], work[i] = work[i], work[pos]
        for j in range(n):
            if j != i and work[j] >> i & 1:
                work[j] ^= work[i]
    return tuple(x >> n for x in work)


def public_tables():
    ex = [1]
    for _ in range(4094):
        t = 2*ex[-1]
        ex.append(t ^ (0x1053 if t >= 4096 else 0))
    assert len(set(ex)) == 4095
    log = {v: i for i,v in enumerate(ex)}
    def prod(x,y):
        return ex[(log[x]+log[y]) % 4095] if x and y else 0
    # h^3=h+1, v^2=v+1, w^2=w+v.
    h = next(x for x in ex if prod(x,prod(x,x)) == x^1)
    v = ex[1365]
    w = next(x for x in ex if prod(x,x) == x^v)
    cols = (1,h,prod(h,h))
    for root in (v,w):
        cols += tuple(prod(root,x) for x in cols)
    back = inverse(cols)
    return cols, back, tuple(apply(back,x) for x in ex)


PUBLIC, INTERNAL, EXP = public_tables()
LOG = {v: i for i,v in enumerate(EXP)}


def mul(a,b):
    return EXP[(LOG[a]+LOG[b]) % 4095] if a and b else 0


def inv(a):
    return EXP[-LOG[a]] if a else 0


@cache
def scale(a, n=12):
    return tuple(mul(a,k) for k in unit(n))


@cache
def sq(n=12):
    return tuple(mul(k,k) for k in unit(n))


def polynomial_mul(a,b):
    result = [0]*(len(a)+len(b)-1)
    for i,u in enumerate(a):
        if u:
            for j,v in enumerate(b):
                result[i+j] ^= mul(u,v)
    return result


@cache
def interpolation(n):
    """Finite evaluation points plus infinity. Return (point, Lagrange column)."""
    if n == 1:
        return ((0,(1,)),)
    product = [1]
    for r in range(n-1):
        product = polynomial_mul(product,[r,1])
    rows = []
    for r in range(n-1):
        q = [1]
        for a in reversed(product[1:-1]):
            q.append(a ^ mul(q[-1],r))
        den = 0
        for a in q:
            den = mul(den,r) ^ a
        rows.append((r,tuple(mul(a,inv(den)) for a in reversed(q))+(0,)))
    return tuple(rows)+((None,tuple(product)),)


def powers(z,n):
    if z is None:
        return (0,)*(n-1)+(1,)
    p = [1]
    for _ in range(n-1):
        p.append(mul(p[-1],z))
    return tuple(p)


def binary_tensor(n):
    """Symmetric multiplication over GF(2). Build CRT projections and lift by interpolation."""
    if n == 3:
        for i in unit(3):
            yield i, mul(i,7)
            for j in unit(3):
                if j < i:
                    yield i^j, mul(i,j)
        return
    # GF(64) = GF(4)[h], GF(4096) = GF(4)[z]. Evaluate at all
    # five points on the projective line, and three quadratic places for n=12.
    d = n//2
    z = 2 if n == 6 else EXP[1]
    zpow = powers(z,2*d-1)
    reduced = tuple(mul(x,c) for x in zpow for c in (1,8))
    convert = inverse(reduced[:n])
    pt = (0,1,8,9,None)
    moduli = [[x,1] if x is not None else None for x in pt]
    if n == 12:
        moduli += [[8,1,1],[9,1,1],[1,8,1]]
    def evaluate(length):
        cols = []
        for j in range(length):
            for c in (1,8):
                out = 0
                offset = 0
                for m in moduli:
                    if m is None:
                        rem = [c if j == length-1 else 0]
                    else:
                        rem = [0]*j+[c]
                        while len(rem) >= len(m):
                            lc = rem.pop()
                            for i,k in enumerate(m[:-1]):
                                rem[len(rem)+1-len(m)+i] ^= mul(lc,k)
                        rem += [0]*(len(m)-1-len(rem))
                    for digit in rem:
                        out |= ((digit & 1) | ((digit >> 2) & 2)) << offset
                        offset += 2
                cols.append(out)
        return tuple(cols)
    projection = evaluate(d)
    lift = tuple(apply(reduced,x) for x in inverse(evaluate(2*d-1)))
    forms = transpose(tuple(apply(projection,c) for c in convert),len(lift))
    def f4(form_a,form_b,lo,hi):
        yield form_a,lo^hi
        yield form_b,lo
        yield form_a^form_b,hi
    def output(pos,k):
        return (lift[pos] if k&1 else 0) ^ (lift[pos+1] if k&8 else 0)
    off = 0
    for m in moduli:
        if m is None or len(m)==2:
            yield from f4(*forms[off:off+2], *lift[off:off+2])
            off += 2
        else:
            a,b,c,e = forms[off:off+4]
            yield from f4(a,b,lift[off]^lift[off+2],lift[off+1]^lift[off+3])
            yield from f4(c,e,*(output(off,mul(k,m[0])) ^ output(off+2,mul(k,1^m[1])) for k in (1,8)))
            yield from f4(a^c,b^e,*lift[off+2:off+4])
            off += 4


TENSOR = {n: tuple(binary_tensor(n)) for n in (3,6,12)}
for n, count in ((3,6),(6,15),(12,42)):
    assert len(TENSOR[n]) == count
    for x in unit(n):
        for y in unit(n):
            assert total(t for f,t in TENSOR[n] if f&x and f&y) == mul(x,y)
