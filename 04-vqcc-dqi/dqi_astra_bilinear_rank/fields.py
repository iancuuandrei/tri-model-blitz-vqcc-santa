"""Independent exact construction of small-field interpolation algorithms.
All coordinates are little-endian. Ambient words use K=0x1053 and
L=K[Y]/(Y^2 + Y + 2048), matching the decoder's lo/hi convention.
"""
from functools import lru_cache, reduce
from itertools import combinations
from operator import xor
from pathlib import Path
import json
import random


def xs(a):
    return reduce(xor, a, 0)


def bits(x):
    while x:
        b = x & -x
        yield b.bit_length() - 1
        x ^= b


def apply(cols, x):
    return xs(cols[i] for i in bits(x))


def coords(cols):
    """Solve over F2, also for rectangular full-column-rank maps."""
    pivots = {}
    for i, u in enumerate(cols):
        tag = 1 << i
        while u:
            k = u.bit_length()
            if k not in pivots:
                pivots[k] = (u, tag)
                break
            v, w = pivots[k]
            u ^= v
            tag ^= w
        if not u:
            raise ValueError("dependent columns")
    def solve(u):
        z = 0
        while u:
            v, w = pivots[u.bit_length()]
            u ^= v
            z ^= w
        return z
    return solve


def mul12(a, b):
    c = 0
    while b:
        if b & 1:
            c ^= a
        b >>= 1
        a <<= 1
        if a & 4096:
            a ^= 0x1053
    return c


def mul(a, b):
    if (a | b) < 4096:
        return mul12(a, b)
    x, y = a & 4095, a >> 12
    z, t = b & 4095, b >> 12
    u = mul12(x, z)
    v = mul12(y, t)
    return (u ^ mul12(2048, v)) | ((mul12(x ^ y, z ^ t) ^ u) << 12)


def power(a, n):
    z = 1
    while n:
        if n & 1:
            z = mul(z, a)
        a = mul(a, a)
        n >>= 1
    return z


def powers(a, n):
    z = 1
    for _ in range(n):
        yield z
        z = mul(z, a)


@lru_cache(None)
def sub(d):
    assert 12 % d == 0
    g = power(2, 4095 // ((1 << d) - 1))
    b = list(powers(g, d))
    return [apply(b, i) for i in range(1 << d)]


def tensor_basis(left, right):
    return [mul(y, x) for y in right for x in left]


@lru_cache(None)
def layout(b, n):
    k = b * n
    assert k in (12, 24)
    F = sub(b)
    B = [F[1 << j] for j in range(b)]
    a = 2 if k == 12 else 4096
    while True:
        V = list(powers(a, n))
        C = tensor_basis(B, V)
        try:
            conv = coords(C)
            break
        except ValueError:
            a += 1
    M = [[F.index(mul(x,y)) for y in F] for x in F]
    return F, B, V, C, conv, M


def field_vectors(b, n, terms):
    """Convert input forms and outputs to canonical binary coordinates.
    Rank 3 for b=2 and rank 6 for b=3 by diagonals and pair sums."""
    F, B, V, C, conv, M = layout(b, n)
    k = b * n
    def function(u):
        def dot(t):
            return xs(M[(u >> (b*i)) % len(F)][(t >> (b*i)) % len(F)]
                      for i in range(n))
        a = [dot(conv(1 << i)) for i in range(k)]
        return [sum(((c >> j) & 1) << i for i,c in enumerate(a)) for j in range(b)]
    for u,v,w in terms:
        f, g, h = function(u), function(v), apply(C,w)
        for i in range(b):
            d = mul(B[i], xs(B))
            yield f[i],g[i],mul(h,d)
            for j in range(i):
                yield f[i]^f[j],g[i]^g[j],mul(h,mul(B[i],B[j]))


def verify(b, n, terms):
    """Reconstruct all n^3 tensor coefficients over the actual base field."""
    F,B,V,C,conv,M = layout(b,n)
    mask = (1 << b*n)-1
    assert all(0 < x <= mask for t in terms for x in t)
    def scale(u,c):
        return sum(M[(u >> (i*b)) % len(F)][c] << (i*b) for i in range(n))
    images = [[scale(w,c) for c in range(len(F))] for _,_,w in terms]
    for i,x in enumerate(V):
        for j,y in enumerate(V):
            z = xs(images[r][M[(u >> (b*i)) % len(F)][(v >> (b*j)) % len(F)]]
                   for r,(u,v,w) in enumerate(terms))
            if conv(mul(x,y)) != z:
                raise ValueError(("bad tensor coefficient",i,j,z,conv(mul(x,y))))
    return True


def ec_point(x, b, d):
    # b=2: y^2 + y = x^3. b=3: y^2 + xy = x^3 + x^2 + 1.
    coeff = 1 if b == 2 else x
    rhs = power(x,3) ^ (0 if b == 2 else (mul(x,x)^1))
    if coeff == 0:
        return power(rhs, 1 << (d-1))
    # Solve y=c*z by Gaussian elimination on z^2+z (kernel {0,1}).
    rhs = mul(rhs,power(mul(coeff,coeff),(1 << d)-2))
    basis = ([1 << i for i in range(d)] if d in (12,24) else
             [sub(d)[1 << i] for i in range(d)])
    try:
        z = apply(basis[1:],coords([mul(i,i)^i for i in basis[1:]])(rhs))
    except KeyError:
        return None
    return mul(z,coeff)


def eco(p,n):
    # L(nO) sorted by pole order 0,2,3,4,...,n
    if p is None:
        return [0]*(n-1)+[1]
    x,y = p
    return [1]+[mul(power(x,(i-3)//2),y) if i&1 else power(x,i//2)
                for i in range(2,n+1)]


def poly(p,n):
    return list(powers(p,n)) if p is not None else [0]*(n-1)+[1]


def eval_cols(row,B):
    return tensor_basis(B,row)


def local_factors(b, E):
    """Evaluate subfield-field products via an exact short interpolation."""
    F = sub(b)
    B = [F[1 << i] for i in range(b)]
    d = len(E)//b
    if d == 1:
        return [([1],1)]
    points = [None] + F[:2*d-2]
    inv = coords([sum(c << (i*b) for i,c in enumerate(col))
                  for col in zip(*[[F.index(t) for t in eval_cols(poly(p,2*d-1),B)]
                                   for p in points])])
    s = E[b]
    assert E == tensor_basis(B,list(powers(s,d)))
    cols = eval_cols(poly(s,2*d-1),B)
    return [(poly(p,d),apply(cols,inv(1 << (i*b)))) for i,p in enumerate(points)]


def field_basis(b,d):
    B = [sub(b)[1 << i] for i in range(b)]
    return tensor_basis(B,list(powers(sub(b*d)[2] if b*d>1 else 1,d)))


def interpolation(b,n,f,place,places):
    """An evaluation map for L(nO) on an elliptic curve, or P^1.
    A place is (point, degree). All maps are implemented as F2 matrices."""
    F,B,V,C,conv,M = layout(b,n)
    k = b*n
    m = sum(d for p,d in places)
    assert m == (2*n if f == eco else 2*n-1)
    A = coords(eval_cols(f(place,n),B))
    out = eval_cols(f(place,m),B)
    raw = [0]*(m*b)
    pieces = []
    off = 0
    for p,d in places:
        E = field_basis(b,d)
        dec = coords(E)
        for j,h in enumerate(eval_cols(f(p,m),B)):
            raw[j] |= dec(h) << off
        cols = eval_cols(f(p,n),B)
        vals = [dec(apply(cols,A(x))) for x in V]
        for row, w in local_factors(b,E):
            def dot(t):
                return F.index(xs(mul(row[j],F[(t >> (j*b)) % len(F)]) for j in range(d)))
            u = sum(dot(t) << (j*b) for j,t in enumerate(vals))
            pieces.append((u,u,dec(w) << off))
        off += b*d
    inv = coords(raw)
    return [(u,v,conv(apply(out,inv(w)))) for u,v,w in pieces]


def ec_pool(b,n,rng):
    F,B,V,*_ = layout(b,n)
    def points(d):
        pts = []
        for x in sub(b*d):
            y = ec_point(x,b,b*d)
            if y is None:
                continue
            pts.append((x,y))
            c = 1 if b == 2 else x
            if c:
                pts.append((x,y^c))
        return pts
    fixed = [(p,1) for p in [None]+points(1)]
    d = 2*n-len(fixed)
    assert d == (3 if b == 2 else 2)
    extra = [p for p in points(d) if p[0] not in F or p[1] not in F]
    count = 0
    for _ in range(200):
        x = rng.randrange(1 << (b*n))
        y = ec_point(x,b,b*n)
        if y is None:
            continue
        try:
            z = interpolation(b,n,eco,(x,y),fixed+[(rng.choice(extra),d)])
        except ValueError:
            continue
        yield z
        count += 1
        if count == 12:
            return
    raise RuntimeError("not enough elliptic seeds")


def binary_bases():
    """Generator powers, a normal basis, and the requested subfield towers."""
    for x in range(1,4096):
        N = [power(x,1<<i) for i in range(12)]
        try:
            coords(N)
            break
        except ValueError:
            pass
    yield "polynomial",[1<<i for i in range(12)]
    yield "normal",N
    for dims in [(2,4,12),(3,12),(4,12),(2,6,12)]:
        B = [1]
        prev = 1
        for d in dims:
            B = tensor_basis(B,list(powers(sub(d)[2],d//prev)))
            prev = d
        coords(B)
        yield "tower_"+"_".join(map(str,dims)),B


def change_basis(terms,B):
    inv = coords(B)
    def dual(u):
        return sum(((x&u).bit_count() & 1) << i for i,x in enumerate(B))
    return [(dual(u),dual(v),inv(w)) for u,v,w in terms]


def verify_binary(terms,B):
    for i,x in enumerate(B):
        for j,y in enumerate(B):
            got = apply(B,xs(w for u,v,w in terms if u>>i&1 and v>>j&1))
            if got != mul(x,y):
                raise ValueError(("bad binary tensor",i,j,got,mul(x,y)))


def pool():
    rng = random.Random(79913)
    # P^1 over F4, one point at infinity, four linear and three degree-two places.
    F = sub(2)
    pairs = [p for p in sub(4) if p < power(p,4)]
    assert len(pairs) == 6
    for i,X in enumerate(combinations(pairs,3)):
        yield "a1",2,6,"crt%02d"%i,interpolation(2,6,poly,2,[(p,1) for p in [None]+F]+[(p,2) for p in X])
    for key,b,n in [("a1",2,6),("a3",3,8)]:
        for i,h in enumerate(ec_pool(b,n,rng)):
            yield key,b,n,"ec%02d"%i,h
    for i,X in enumerate(combinations([None]+sub(3),7)):
        yield "a2",3,4,"toom%02d"%i,interpolation(3,4,poly,2,[(p,1) for p in X])
    # P^1 over F16. Express each of the 11 products by 3 products over F4.
    for i in range(32):
        X = rng.sample([None]+sub(4),11)
        B = field_basis(2,2)
        X0 = layout(2,12)[2]
        X1 = tensor_basis(B,list(powers(X0[1],6)))
        dec = coords(X1)
        conv = layout(2,12)[4]
        enc = coords(B)
        inv = coords([sum(c << (4*j) for j,c in enumerate(col))
                      for col in zip(*[[enc(v) for v in eval_cols(poly(p,11),B)] for p in X])])
        out = eval_cols(poly(X0[1],11),B)
        terms = []
        for j,p in enumerate(X):
            vals = [enc(apply(eval_cols(poly(p,6),B),dec(x))) for x in X0]
            for row,w in local_factors(2,B):
                u = sum(sub(2).index(mul(row[0],sub(2)[t&3])^mul(row[1],sub(2)[t>>2])) << (k*2)
                        for k,t in enumerate(vals))
                terms.append((u,u,conv(apply(out,inv(enc(w)<<(4*j))))))
        yield "a4",2,12,"tower%02d"%i,terms


def save(name,b,n,rows,B=None):
    if B is None:
        verify(b,n,rows)
    else:
        verify_binary(rows,B)
    Path("seeds",name+".txt").write_text(f"{b} {n} {len(rows)}\n"+
            "".join(f"{u:x} {v:x} {w:x}\n" for u,v,w in rows))


def generate():
    assert len(set(powers(2,4095)))==4095
    assert xs(power(2048,1<<i) for i in range(12))==1
    Path("seeds").mkdir(exist_ok=True)
    bases = dict(binary_bases())
    binary = []
    counts = {}
    for key,b,n,kind,h in pool():
        verify(b,n,h)
        g = list(field_vectors(b,n,h))
        verify_binary(g,[1 << i for i in range(b*n)])
        assert len(g) == dict(a1=42,a2=42,a3=102,a4=99)[key]
        if key != "a2":
            save(key+"_"+kind,b,n,h)
        if b*n == 12:
            binary.append((kind,g))
            save("a2_"+kind,1,12,g,bases["polynomial"])
        counts[key+"_"+kind[:2]]=counts.get(key+"_"+kind[:2],0)+1
    for basis,B in bases.items():
        for i in [0,20,32]:
            kind,g = binary[i]
            save("a2_"+kind+"__"+basis,1,12,change_basis(g,B),B)
    Path("seeds/bases.json").write_text(json.dumps(bases,indent=2))
    print("Constructed and checked",counts,"plus",len(bases)*3,"binary coordinate tests")


def read(path):
    head,*body=Path(path).read_text().splitlines()
    b,n,r=map(int,head.split())
    rows=[tuple(int(t,16) for t in line.split()) for line in body]
    assert len(rows)==r and all(len(row)==3 for row in rows)
    return b,n,rows


def canonical(path):
    b,n,rows = read(path)
    if b==1:
        B=dict(binary_bases())[Path(path).stem.split("__")[1].split(".")[0]] if "__" in str(path) else [1<<i for i in range(12)]
        verify_binary(rows,B)
        inv=coords(B)
        g=change_basis(rows,[inv(1<<i) for i in range(12)])
    else:
        verify(b,n,rows)
        g=list(field_vectors(b,n,rows))
    verify_binary(g,[1<<i for i in range(b*n)])
    return g


if __name__=="__main__":
    generate()
