# SPDX-License-Identifier: Apache-2.0
"""Fixed Google VQCC DQI [4095,4025,71] only. Apache-2.0 clean-room.

R31 max_merge. The program itself reads only the R06 moment columns and JSON
references. No old program is imported. Run from this directory through guard.
Field coordinates, fixture conventions, and tensor references in REPORT.md.
"""
from pathlib import Path
from collections import Counter
from functools import cache
from hashlib import sha256
import json
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
N, K, Z = 35, 2048, np.uint16


def receipt(i, name):
    path = LAB / ('free_width_arch_%02d' % i) / 'receipts' / (name + '.json')
    return json.loads(path.read_text(encoding="utf-8-sig"))["VERIFIED"]


def eq(a, b):
    if not np.array_equal(a, b):
        raise AssertionError((a.shape, b.shape, np.argwhere(a != b)[:3].tolist()))


def canonical(a):
    return np.ascontiguousarray(a.T, dtype='<u2').tobytes()


def zero(*shape):
    return np.zeros(shape, dtype=Z)


# Same GF(4096) coordinates as source76/chart63.py. As in R29 max_frontier,
# zero factors use the unused high part of a duplicated logarithm table.
def pm(a, b, mod=0x1053):
    a, b = int(a), int(b)
    v = 0
    while b:
        if b & 1:
            v ^= a
        a <<= 1
        if a >= 1 << (mod.bit_length()-1):
            a ^= mod
        b >>= 1
    return v


def power(x, n):
    t = 1
    for _ in range(n):
        t = pm(t, x)
    return t


def tables():
    for g in range(2, 128):
        exp = zero(16384)
        logs = np.full(4096, 8191, Z)
        t = 1
        for i in range(4095):
            if logs[t] != 8191:
                break
            exp[i], logs[t] = t, i
            t = pm(t, g)
        else:
            assert t == 1
            exp[4095:8190] = exp[:4095]
            inv = exp[4095-logs.clip(0, 4095)]
            inv[0] = 0
            return exp, logs, inv
    raise AssertionError


EXP, LOG, INV = tables()


def mul(x, y):
    return EXP[LOG[x]+LOG[y]]


ELTS = np.arange(4096, dtype=Z)
SQ = mul(ELTS, ELTS)
KR = mul(K, ELTS)
ROOT = np.argsort(SQ).astype(Z)
assert (mul(ELTS, INV)[1:] == 1).all() and not (SQ ^ ELTS ^ K == 0).any()
assert ROOT[K] == 2464


def em(x, y):
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    ac = mul(a, c)
    return np.stack((ac ^ KR[mul(b, d)], ac ^ mul(a ^ b, c ^ d)), -2)


def inv_e(x):
    a, b = x
    return mul(np.stack((a ^ b, b)), INV[SQ[a] ^ mul(a, b) ^ KR[SQ[b]]])


def lin(a, x):
    out = zero(len(a), x.shape[1])
    for i, row in enumerate(a):
        use = np.flatnonzero(row)
        if len(use):
            out[i] = np.bitwise_xor.reduce(mul(row[use, None], x[use]), axis=0)
    return out


def invmat(a):
    n = len(a)
    w = np.column_stack((a, np.eye(n, dtype=Z)))
    for i in range(n):
        pivot = i + np.flatnonzero(w[i:, i])[0]
        w[[pivot, i]] = w[[i, pivot]]
        w[i] = mul(w[i], INV[w[i, i]])
        v = w[:, i].copy()
        v[i] = 0
        w ^= mul(v[:, None], w[i])
    eq(w[:, :n], np.eye(n, dtype=Z))
    return w[:, n:]


def const(b, x=1):
    return np.full((1, b), x, dtype=Z)


def prod(a, b):
    if len(a) < len(b):
        a, b = b, a
    if not len(b):
        return zero(0, a.shape[-1])
    if len(b) == 1 and (b[0] == 1).all() and a.shape[-1] >= b.shape[-1]:
        return a.copy()
    z = zero(len(a)+len(b)-1, max(a.shape[-1], b.shape[-1]))
    for j in range(len(b)):
        z[j:j+len(a)] ^= mul(a, b[j])
    return z


def addq(a, b):
    # a + q b. Empty arrays stand for the zero polynomial.
    if len(b):
        assert len(a) == len(b)+2
        a[2:] ^= b
        a[1:-1] ^= b
        a[:-2] ^= KR[b]
    return a


@cache
def qpow(n):
    v = const(1)
    for _ in range(n):
        v = addq(zero(len(v)+2, 1), v)
    return v[:, 0]


def high(x, k):
    # q^k star x. The characteristic-two sparsity is used only linearly.
    v = x
    while k:
        p = k & -k
        k -= p
        w = v[2*p:] ^ v[p:-p]
        w ^= mul(qpow(p)[0], v[:-2*p])
        v = w
    return v


def hankel(a, x, m):
    # Dual of multiplying a by a length-m polynomial, on offsets 0..m-1.
    v = zero(m, x.shape[-1])
    if not len(a):
        return v
    assert len(x) >= m+len(a)-1
    if len(a) == 1 and (a[0] == 1).all():
        return x[:m].copy()
    for i, c in enumerate(a):
        v ^= mul(c, x[i:i+m])
    return v


@cache
def Laurent(n):
    # u_j = [X^(-j-1)] U / q^n. This matrix takes the 2n u_j back to U.
    c = qpow(n)
    out = zero(2*n, 2*n)
    for i in range(2*n):
        out[i, :2*n-i] = c[i+1:]
    return out


@cache
def taylor(degree, n):
    # R31 uses X=theta+t for series recovery, with no homogeneous factor.
    # This map evaluates P(theta+t) to order n over E.
    powers = [(1, 0)]
    for _ in range(degree):
        a, b = powers[-1]
        powers.append((int(KR[b]), a ^ b))
    out = zero(n, 2, degree+1)
    for k in range(degree+1):
        for j in range(min(k+1, n)):
            if (j & k) == j:
                out[j, :, k] = powers[k-j]
    return out.reshape(2*n, degree+1)


@cache
def from_jets(n):
    return invmat(lin(taylor(2*n-1, n), Laurent(n)))


def series_div(num, den):
    # Literal schoolbook inverse check independent from the arithmetic model.
    assert den[0].any(0).all()
    z = np.empty_like(num)
    s = inv_e(den[0])
    for i in range(len(num)):
        r = num[i].copy()
        if i:
            r ^= np.bitwise_xor.reduce(em(den[1:i+1], z[:i][::-1]), axis=0)
        z[i] = em(r, s)
    return z


def backward(pair):
    # No weight, frame, tape, branch flag or reference enters here.
    den = lin(taylor(35, N), SQ[pair[:36]]).reshape(N, 2, -1)
    num = lin(taylor(34, N), SQ[pair[36:]]).reshape(N, 2, -1)
    u = series_div(num, den)
    return ROOT[lin(from_jets(N), u.reshape(70, -1))][::-1]


@cache
def qdigits(n):
    a = zero(2*n, 2*n)
    for i in range(n):
        a[:2*i+1, 2*i] = qpow(i)
        a[1:2*i+2, 2*i+1] = qpow(i)
    return a, invmat(a)


def jump(u, v, e):
    h = 2*e+1
    b = u.shape[1]
    if not e:
        d = inv_e(u[:2])
        if v is not None:
            d = em(d, v[:2])
        return (d, const(b), const(b), zero(0, b))
    n = e+1
    cv = qdigits(n)[0]
    t = taylor(2*n-1, n)
    w = lin(t, cv)
    den = lin(w, u[2*e:2*h]).reshape(n, 2, -1)
    if v is None:
        num = zero(n, 2, b)
        num[0, 0] = 1
    else:
        num = lin(w, v[:2*n]).reshape(n, 2, -1)
    d = lin(invmat(t), series_div(num, den).reshape(2*n, -1))
    q = np.tile(qpow(e)[:, None], (1, b))
    return d, q, q, zero(h-1, b)


def groups(a):
    for v in np.unique(a):
        yield int(v), np.flatnonzero(a == v)


def traceone(c):
    w = 0
    for _ in range(12):
        w ^= c
        c = int(SQ[c])
    return w == 1


@cache
def family():
    # R24 neon_compat via R29 max_sparse, R28 conjugate.
    sub = [x for x in range(4096) if power(x, 64) == x]
    s4 = [x for x in sub if power(x, 4) == x]
    s8 = [x for x in sub if power(x, 8) == x]
    y = next(x for x in sub if x not in s8)
    coset = lambda x: min(x ^ a for a in sub)
    invalid = {coset(x) for x in (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502)}
    seeds = sorted({coset(x) for x in range(4096) if traceone(x)} - invalid)
    sets = tuple(tuple(a ^ s for a in g) for s, g in
                 zip(seeds, ([0], [0, 1], s4, s8, s8+[x ^ y for x in s8])))
    allc = {c for g in sets for c in g}
    assert len(allc) == 31 and 2464 not in allc
    assert all(traceone(c) for c in allc)
    return sets


@cache
def pad(h):
    p = zero((h % 2)+1, 1)
    p[-1] = 1
    for j, group in enumerate(family(), 1):
        if h >> j & 1:
            for c in group:
                p = prod(p, np.array([[c], [1], [1]], Z))
    assert len(p) == h+1
    return SQ[p]


# Pricing on 35 regular active positions only. R13 arithmetic prices.
# Modes row and D start at the root and have implicit V=1.
def costf(a, b):
    return a+b+1 if min(a, b)>0 else 0


def merge(k, r, mode):
    f = costf(k, r)+costf(k-1, r-1)
    g = costf(k, r-1)+costf(k-1, r-2)
    a = costf(k-1, r)+costf(k-2, r-1)
    b = costf(k-1, r-1)+costf(k-2, r-2)
    return dict(D=f, row=f+g, col=f+a, mat=f+a+g+b)[mode]


def transport(k, r, top):
    degrees = [k,k-1] if top else [k,k-1,k-1,k-2]
    return sum(2*r+d for d in degrees if d>0)


def children(mode):
    return ('row' if mode in ('D','row') else 'mat',
            'col' if mode in ('D','col') else 'mat')


@cache
def dp(n, mode):
    top = mode in ('D', 'row')
    if n == 1:
        return (228+(0 if top else 99), 0, dict(inverse=228, ratio=0 if top else 99))
    best = None
    for k in range(1, n):
        r = n-k
        lm, rm = children(mode)
        c = Counter(dp(k, lm)[2])+Counter(dp(r, rm)[2])
        c['transport'] += 42*transport(k, r, top)
        c['join'] += 42*merge(k, r, mode)
        v = sum(c.values())
        if best is None or v < best[0]:
            best = (v, k, c)
    return best


def trim(mat, mode):
    f, g, a, b = mat
    return (f, g if mode in ('row','mat') else None,
            a if mode in ('col','mat') else None, b if mode == 'mat' else None)


def join(left, right, mode):
    f, g, a, b = left
    j, s, c, t = right
    d = addq(prod(f, j), prod(g, c))
    e = addq(prod(f, s), prod(g, t)) if mode in ('row','mat') else None
    h = addq(prod(a, j), prod(b, c)) if mode in ('col','mat') else None
    w = addq(prod(a, s), prod(b, t)) if mode == 'mat' else None
    return d, e, h, w


def cross(mat, x, y, r):
    # The upper row multiplies x. When y is the moment vector of 1/q^n,
    # its only nonzero entry is beyond both windows.
    f, g, a, b = mat
    u = hankel(f, x, 2*r)
    v = hankel(g, high(x, 1), 2*r)
    if y is not None:
        u ^= hankel(a, y, 2*r)
        v ^= hankel(b, high(y, 1), 2*r)
    return u, v


@cache
def grid(n):
    return lin(qdigits(n)[1], Laurent(n))


def select(mat, ix):
    return tuple(x[:, ix] if x is not None else None for x in mat)


def solve(x, y, mode, batch):
    """Longest complete prefix, grouped by length in the word experiment.

    Inputs are the two Laurent vectors. A grouped branch can cross a requested
    cut in a single odd block. x, y are never a list of quotient digits.
    """
    n, size = len(x)//2, x.shape[-1]
    assert (y is None) == (mode in ('D','row'))
    lm, rm = children(mode)
    k = dp(n, mode)[1]
    if k:
        segments = solve(high(x, n-k), None if y is None else high(y, n-k), lm, batch)
    else:
        segments = [(0, np.arange(size), None)]
    out = []

    def advance(ids, a, m):
        if a == n:
            out.append((n, ids, trim(m, mode)))
            return
        u, v = cross(m, x[:, ids], None if y is None else y[:, ids], n-a)
        if mode == 'row' and n == 16 and a == 10:
            batch.projection(m, x[:, ids], u, v)
        for t, idx, right in solve(u, v, rm, batch):
            left = select(m, idx)
            m2 = join(left, right, mode) if t else trim(left, mode)
            out.append((a+t, ids[idx], m2))

    for a, ids, m in segments:
        if a:
            advance(ids, a, m)
            continue
        # A leading jump which did not fit the short call is opened once,
        # at the first ancestor with room. Otherwise expose length zero.
        u0 = lin(grid(n), x[:, ids])
        v0 = lin(grid(n), y[:, ids]) if y is not None else None
        nz = u0.any(0)
        order = np.where(nz, (u0 != 0).argmax(0)//2, n)
        for e, loc in groups(order):
            h = 2*e+1
            if h > n:
                out.append((0, ids[loc], None))
            else:
                batch.blocks[h] += len(loc)
                m = jump(u0[:, loc], None if v0 is None else v0[:, loc], e)
                advance(ids[loc], h, trim(m, lm if h < n else mode))
    assert sum(len(ids) for _, ids, _ in out) == size
    return out


@cache
def extension():
    # alpha of H/q^18 up to position 70, linearly continued using q^18.
    m = zero(71, 36)
    m[:36] = np.eye(36, dtype=Z)
    for i in range(35):
        m[i+36] = lin(qpow(18)[None, :-1], m[i:i+36])[0]
    return m


def numerator(f, alpha):
    # A has degree <35. H and A can therefore be compared modulo q^18.
    w = lin(extension(), high(alpha, 17))
    z = hankel(f, w[1:], 35)
    return lin(Laurent(18)[:35, 1:], z)


def forward(raw, batch):
    u = SQ[raw[::-1]]
    size = raw.shape[1]
    d = zero(36, size)
    deg = np.full(size, -1, np.int16)
    for a, ids, m in solve(u, None, 'D', batch):
        assert (deg[ids] == -1).all()
        deg[ids] = a
        f = m[0] if a else const(len(ids))
        d[:, ids] = prod(f, pad(35-a))
    assert (deg >= 0).all() and d[-1].all()
    a = numerator(d, u)
    return ROOT[np.vstack((d, a))], deg


class Trial:
    def __init__(self):
        self.blocks = Counter()
        self.cuts = Counter()

    def projection(self, mat, x, u, v):
        self.cuts['main'] += x.shape[1]


# R06 read-only comparison columns, R28 fresh and singular, R29 last,
# R13 forced odd starts and endings with the inverse public wiring applied.
def moments(x, e):
    w = mul(x, e)
    s = zero(70, w.shape[-1])
    for j in range(70):
        s[j] = np.bitwise_xor.reduce(w, 0)
        w = mul(x, w)
    return s


def challenge():
    records = receipt(28, 'fresh')['cases'] + receipt(28, 'singular')['construction']
    records += receipt(28, 'order_samples')['cohorts']['blind']['examples']
    records += receipt(28, 'fixed_order')['cohorts']['locked']['examples']
    out = []
    for i, row in enumerate(records):
        x = np.array(row.get('roots', row.get('original_points')), Z)[:, None]
        e = np.array(row['amplitudes'], Z)[:, None] if i<11 else np.arange(1, len(x)+1, dtype=Z)[:, None]
        out.append(moments(x, e))
    return np.hstack(out)


def synthetic():
    # Force odd blocks on either side by prescribed powers of q. R13 odd.py.
    out = []
    for m in range(1, N+1):
        x = np.arange(1, m+1, dtype=Z)[:, None]
        diff = x ^ x.T
        np.fill_diagonal(diff, 1)
        slope = np.ones_like(x)
        for col in diff.T:
            slope = mul(slope, col[:, None])
        q = SQ[x] ^ x ^ K
        powers = [np.ones_like(x)]
        for _ in range(N):
            powers.append(mul(powers[-1], q))
        powers = np.hstack([powers[k] for e in range((m+1)//2)
                            for k in (35-e, 36-m+e)])
        out.append(moments(x, INV[mul(mul(slope, x), powers)]))
    return ROOT[np.hstack(out)[::-1]]


def data():
    mm = np.load(LAB / 'free_width_arch_06/tmp/tape.npy', mmap_mode='r', allow_pickle=False)
    assert mm.shape == (103078, 141) and mm.dtype == Z
    return mm[:, :70].T


# A compact *word boundary* between the two root subproblems.
# No field or length other than this fixed-size array and the 5-bit cut tag
# is consumed by resume(). The Python internals are not a wire allocation.
@cache
def jet_of_laurent(r, h):
    return lin(taylor(2*r-1, h), Laurent(r))


@cache
def invert_taylor(h):
    return invmat(taylor(2*h-1, h))


@cache
def jets_of_digits(h):
    return lin(taylor(2*h-1, h), qdigits(h)[0])


@cache
def digits_of_jets(h):
    return invmat(jets_of_digits(h))


def tiled(x, h):
    z = zero(2*h, x.shape[-1])
    z[:min(2*h, len(x))] = x[:2*h]
    return z


def ratio(a, b, h):
    if h == 1:
        return em(tiled(a, 1), inv_e(tiled(b, 1)))
    x = lin(jets_of_digits(h), tiled(a, h)).reshape(h, 2, -1)
    y = lin(jets_of_digits(h), tiled(b, h)).reshape(h, 2, -1)
    return lin(digits_of_jets(h), series_div(x, y).reshape(2*h, -1))


def qproduct(d, x):
    # Both inputs and output use 1,X,q,Xq,.... d has an even number of words.
    if len(d) == 2:
        s = (len(x)+1)//2
        y = tiled(x, s).reshape(s, 2, -1)
        z = zero(2*s+1, x.shape[-1])
        z[:-1] = em(d, y).reshape(2*s, -1)
        z[2::2] ^= mul(d[1], y[:, 1])
        return z[:len(x)+1]
    a = lin(qdigits(len(d)//2)[0], d)
    b = lin(qdigits((len(x)+1)//2)[0][:len(x), :len(x)], x)
    w = prod(a, b)
    return lin(qdigits((len(w)+1)//2)[1][:len(w), :len(w)], w)


def move(f, g, j, c, steps):
    """Peel from the end of one row into the front of the adjacent column.

    No list of quotients. The inverse swaps the two operand pairs and uses
    the same rule with the same degree distance. All four arrays in q basis.
    """
    while steps:
        assert g.any(0).all()
        ords = (g != 0).argmax(0)//2
        if not (ords == ords[0]).all():
            out = [zero(len(w)+shift, w.shape[1]) for w, shift in
                   zip((f,g,j,c), (-steps,-steps,steps,steps))]
            for e, ids in groups(ords):
                r = move(*(w[:, ids] for w in (f,g,j,c)), steps)
                for dst, src in zip(out, r):
                    dst[:, ids] = src
            return out
        e = int(ords[0])
        h = 2*e+1
        assert steps >= h
        f0 = g[2*e:]
        d = ratio(f, f0, e+1)
        z = f ^ qproduct(d, f0)
        assert not z[:h+1].any()
        newj = qproduct(d, j)
        newj[h+1:] ^= c
        newc = zero(len(j)+2*e, j.shape[1])
        newc[2*e:] = j
        f, g, j, c = f0, z[h+1:], newj, newc
        steps -= h
    return f, g, j, c


def basisq(a, undo=False):
    if len(a) < 3:
        return a.copy()
    return lin(qdigits((len(a)+1)//2)[0 if undo else 1][:len(a), :len(a)], a)


def transfer(f, g, j, c, a, back=False):
    def go(rows):
        return tuple(basisq(w, True) for w in move(*(basisq(w) for w in rows), a))
    if back:
        l, m, x, y = go((j, c, f, g))
        return x, y, l, m
    return go((f, g, j, c))


def root_packet(raw, batch):
    x = SQ[raw[::-1]]
    b = x.shape[1]
    packet = zero(72, b)
    tag = np.full(b, -1, np.int16)
    for a, ids, mat in solve(high(x, 12), None, 'row', batch):
        assert (tag[ids] == -1).all()
        tag[ids] = a
        if a == 0:
            packet[:70, ids] = x[:, ids]
            continue
        r = 35-a
        u, v = cross(mat, x[:, ids], None, r)
        h = a//2+1
        t = np.vstack((mat[1], u, high(v, r-h)))
        assert len(t) == 71+(a%2 == 0)
        packet[:len(t), ids] = t
    assert (tag >= 0).all() and (tag <= 23).all()
    return tag, packet


def open_packet(a, p):
    b = p.shape[-1]
    if not a:
        v = zero(70, b)
        v[-1] = 1
        return const(b), zero(0, b), p[:70], v
    r, h = 35-a, a//2+1
    g, u = p[:a], p[a:a+2*r]
    short = p[a+2*r:a+2*r+2*h]
    assert not p[a+2*r+2*h:].any()
    # FV=1+qGU. q(theta+t)=t+t^2. The first h jets determine F.
    uj = lin(jet_of_laurent(r, r), u).reshape(r, 2, b)
    gj = lin(taylor(a-1, r), g).reshape(r, 2, b)
    z = zero(r, 2, b)
    for i in range(r-1):
        z[i+1:] ^= em(gj[i], uj[:r-i-1])
    z[1:] ^= z[:-1].copy()
    z[0, 0] = 1
    vj = lin(jet_of_laurent(h, h), short).reshape(h, 2, b)
    f = lin(invert_taylor(h), series_div(z[:h], vj).reshape(2*h, b))
    assert not f[a+1:].any()
    f = f[:a+1]
    v = short
    if r>h:
        fj = lin(taylor(a, r), f).reshape(r, 2, b)
        v = lin(from_jets(r), series_div(z, fj).reshape(2*r, b))
        eq(high(v, r-h), short)
    return f, g, u, v


def resume(tag, packet, batch):
    # Only the packet enters. j,c are the *padded* right column.
    out = zero(71, len(tag))
    degree = np.full(len(tag), -1, np.int16)
    for a, ids in groups(tag):
        f, g, u, v = open_packet(a, packet[:, ids])
        r = 35-a
        j, c = zero(r+1, len(ids)), zero(r, len(ids))
        for t, ix, right in solve(u, v, 'col', batch):
            assert (degree[ids[ix]] == -1).all()
            degree[ids[ix]] = a+t
            h = pad(r-t)
            if t:
                j[:, ix] = prod(right[0], h)
                c[:, ix] = prod(right[2], h)
            else:
                j[:, ix] = h
        unit, empty, d, num = transfer(f, g, j, c, a)
        eq(unit, const(len(ids)))
        assert not len(empty) and d[-1].all()
        for w, original in zip(transfer(unit, empty, d, num, a, True), (f,g,j,c)):
            eq(w, original)
        # Reconstruct the two original dual windows from the output and the
        # exposed right column only. These computations are comparison checks.
        den = lin(taylor(35, r), d).reshape(r, 2, -1)
        for q, ref in ((c, u), (j, v)):
            top = lin(taylor(len(q)-1, r), q).reshape(r, 2, -1)
            rec = lin(from_jets(r), series_div(top, den).reshape(2*r, -1))
            eq(rec, ref)
        out[:, ids] = np.vstack((d, num))
    assert (degree>=0).all()
    return ROOT[out], degree


def planes(x):
    return [int.from_bytes(np.packbits((v >> j) & 1, bitorder='little'), 'little')
            for v in x for j in range(12)]


def extend_basis(pivots, x):
    # Constant one was inserted first. The rank minus one is the affine
    # dimension of the bit columns on precisely this finite list of rows.
    for value in planes(x):
        while value:
            i = value.bit_length()-1
            if i not in pivots:
                pivots[i] = value
                break
            value ^= pivots[i]
    return len(pivots)-1


def affine(raw):
    x = SQ[raw[::-1]]
    b = x.shape[1]
    one = {b-1:(1 << b)-1}
    y = zero(70, b)
    y[-1] = 1
    f, g, u = const(b), zero(0, b), x
    rows = []
    for k in range(1, 35):
        r = 35-k
        # Independent serial computation of each potential root cut.
        lo = lin(Laurent(1), high(u, r))
        vo = lin(Laurent(1), high(y, r))
        assert lo.any(0).all() and vo.any(0).all()
        d = em(inv_e(lo), vo)
        f, g = addq(prod(f,d), g), f
        u, y = mul(d[0], u[:-2]) ^ mul(d[1], u[1:-1]) ^ y[:-2], high(u, 1)
        if k == 23:
            p, q = cross((f,g,None,None), x, None, r)
            eq(p, u)
            eq(q, y)
            packet_basis = one.copy()
            compressed = extend_basis(packet_basis, np.vstack((g,u,y)))
            assert compressed <= 852
        pivots = one.copy()
        fg = extend_basis(pivots, np.vstack((f,g)))
        pre = extend_basis(pivots.copy(), x[:2*r+k+1])
        single = extend_basis(pivots, u)
        post = extend_basis(pivots, y)
        rows.append(dict(k=k, r=r, affine_FG=fg, affine_before=pre, affine_after=post,
                         affine_FGU=single, peak=max(pre,post)))
    best = min(z['peak'] for z in rows)
    return dict(model='Both root frames must have simultaneous affine bit readout at the specified cuts.',
                weighted_rows=b, sha256=sha256(canonical(raw)).hexdigest(),
                first_index=102400-b, last_index=102399,
                best_peak_Q=best, optimal_k=[z['k'] for z in rows if z['peak']==best],
                gap_to_880=best-880, compressed_affine_k23=compressed, by_k=rows)


if __name__ == '__main__':
    a=affine(data()[:,102400-2048:102400])
    print(a)
