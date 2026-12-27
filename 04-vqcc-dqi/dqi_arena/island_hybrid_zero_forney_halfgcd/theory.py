# SPDX-License-Identifier: Apache-2.0
"""Independent field-word test of the two interleaved residue solves."""
from field import EXP, inv, mul, total, polynomial_mul as convolution
from random import Random


def evaluate(c, a):
    v = 0
    for t in c:
        v = mul(v, a) ^ t
    return v


def solve(b, a, rhs, trace):
    """Replace R by A^-1 R mod B, coefficients descending, allowing a gcd."""
    d = len(a)
    g, v = [], [1]
    result = [[] for _ in rhs]
    prev = False
    for m in range(d, 0, -1):
        gap = m > 1 and not a[0]
        if gap:
            a = a[1:] + [0]
        if not a[0]:
            a[0] = 1
        recip = inv(a[0])
        p = mul(b[0], recip)
        q = mul(b[1] ^ (mul(p, a[1]) if m > 1 else 0), recip)
        prod = convolution([p, q], a)
        tail = [x^y for x,y in zip(b, prod, strict=True)]
        assert tail[:2] == [0,0]
        for j, r in enumerate(rhs):
            t = mul(r[0], recip)
            rhs[j] = [x ^ mul(t,y) for x,y in zip(r[1:],a[1:],strict=True)]
            if gap:
                result[j] = [t] + result[j]
            else:
                z = [t]+result[j]
                u = convolution([z[1],t] if prev else [t], g if prev else v)
                result[j] = [x^y for x,y in zip([0]*(1+prev)+z[1+prev:], u,strict=True)]
        if gap:
            trace.append(bool(tail[2:] and any(rhs[0]+rhs[1])))
            b, a = [0]+tail[2:], a[:-1]
            g, v = v, [p,q]+g
        else:
            b, a = a, tail[2:]
            if prev:
                assert p == 0
                g, v = [0]+v[2:], [0]+g
                coeff = defer + [q]
            else:
                coeff = [p,q]
            prod = convolution(coeff, v[prev:])
            g,v = v,[x^y for x,y in zip([0,0]+g,prod,strict=True)]
        if gap:
            defer = [p,q]
        prev = gap
    return result


def value(u, high, trace):
    d = (len(u)-2)//2
    u = [mul(x,inv(u[0])) for x in u]
    h = high[::-1]
    om = convolution(u,h)[:2*d+1]
    b = u[::2]
    a = [x^mul(u[1],y) for x,y in zip(u[1::2],b)][1:]
    rhs = [om[1::2], [x^mul(y,h[0]) for x,y in zip(om[2::2], b[1:])]]
    rows = solve(b,a,rhs,trace)
    t = []
    for i in range(d):
        for j in range(2):
            rows[j][i] ^= total(mul(rows[j][k],b[i-k]) for k in range(i))
            t.append(rows[j][i])
    last = h[0] ^ total(mul(rows[0][k],b[d-k]) for k in range(d))
    out = convolution(u,t+[last])[:2*d+1]
    return out


def check(n=4000):
    rng = Random(72717)
    errors = found = 0
    for i in range(n):
        k = i%36
        roots = rng.sample(range(4095),k)
        weights = [rng.randrange(1,4096) for _ in roots]
        u = [1]
        h = [0]*35
        for r,w in zip(roots,weights):
            u = convolution(u,[EXP[r],1])
            for j in range(35):
                h[j] ^= mul(w,EXP[((36+j)*r)%4095])
        u += [0]*(36-len(u))
        trace = []
        out = value(u,h,trace)
        if any(trace):
            found += 1
        if any(evaluate(out,EXP[-r])!=mul(w,EXP[(70*r)%4095]) for r,w in zip(roots,weights)):
            errors += 1
            if errors<5: print(i,k,trace,roots,out)
    print(n, 'cases,', found,'interior gaps,',errors,'wrong')
    assert errors == 0


if __name__ == '__main__':
    check()
