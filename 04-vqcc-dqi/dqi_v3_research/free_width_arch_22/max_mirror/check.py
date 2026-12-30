# SPDX-License-Identifier: Apache-2.0
r"""A folded first column, scalar coefficient oracle and in-place stack update.
Only the fixed public Google VQCC DQI bounded-distance Reed-Solomon benchmark.
python -I -B ..\guard.py check.py

j supplies the GF(4096) words, canonical byte order and read-only input map.
R14 supplies the 70x70 input chart, small q/t chart, and synthetic moments.
The mirror, translation, interpolation ledger and strip/push clock below are
local. No other experiment is launched. The only persisted outputs are JSON.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import hashlib, importlib.util, json, sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / 'free_width_arch_11' / 'chair'))
import fold as j
P14 = LAB / 'free_width_arch_14' / 'max_foldjet' / 'check.py'
spec = importlib.util.spec_from_file_location('mirror_chart', P14)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

N, T, B, K = 35, np.int32, 4095, 2048
fm, fi = j.mul, j.I
base = np.arange(4096, dtype=T)
kb, fs = fm(K, base), fm(base, base)
xor = np.bitwise_xor.reduce


def eq(x, y):
    if not np.array_equal(x, y):
        raise AssertionError((np.shape(x), np.shape(y), np.argwhere(x != y)[:3].tolist()))


def enc(x):
    return x[..., 0, :] ^ (x[..., 1, :] << 12)


def dec(x):
    return np.stack((x & B, x >> 12), axis=-2)


def bar(x):
    return x ^ (x >> 12)


def tr(x):
    return x >> 12


def sq(x):
    b = fs[x >> 12]
    return (fs[x & B] ^ kb[b]) ^ (b << 12)


def mul(x, y):
    a, b = x & B, x >> 12
    c, d = y & B, y >> 12
    u = fm(a, c)
    return (u ^ kb[fm(b, d)]) ^ ((u ^ fm(a ^ b, c ^ d)) << 12)


def inv(x):
    a, b = x & B, x >> 12
    n = fs[a] ^ fm(a, b) ^ kb[fs[b]]
    assert n.all()
    return fm(a ^ b, fi[n]) ^ (fm(b, fi[n]) << 12)


def empty(n, w):
    return np.zeros((n, w), T)


def groups(keys):
    for k in np.unique(keys):
        yield int(k), np.flatnonzero(keys == k)


def first(x):
    nz = x != 0
    return np.where(nz.any(0), nz.argmax(0), len(x)) if len(x) else np.zeros(x.shape[1], T)


def lowlen(d):
    return (d+2)//2


def get(p, d, k):
    # A reflected read is just a linear map, not a second half.
    if k <= d//2:
        return p[k]
    return bar(p[d-k])


def expand(p, d):
    # Vectorized scalar reads, used by the numerical evaluator and assertions.
    assert len(p) == lowlen(d)
    if d >= 0 and not d & 1:
        assert not tr(p[-1]).any()
    return np.concatenate((p, bar(p[:(d+1)//2][::-1])))


def pack(f, a, i):
    # One single GF(4096) word and i K slots. Last slot is F0 for i>0.
    assert len(f) == lowlen(i) and len(a) == lowlen(i-1)
    assert f[0].all()
    if i & 1:
        t = np.concatenate((a[::-1], f[::-1]))
    else:
        t = np.concatenate((f[-1:], a, f[:-1][::-1]))
    assert len(t) == i+1 and not tr(t[0]).any()
    return t


def unpack(t):
    i = len(t)-1
    assert not tr(t[0]).any() and t[-1].all()
    if i & 1:
        return t[i//2+1:][::-1], t[:i//2+1][::-1]
    return np.concatenate((t[1+i//2:][::-1], t[:1])), t[1:1+i//2]


# d is stored only through coefficient e. On a column of size n,
# B=A/t^e, m=n-(2e+1), C=(F+dB)/t^(e+1).
# The two rows just exchange roles. Positions 0..e-1 of A are block zeros.
def middle(c, b, d, l, e):
    """XOR the folded interior of d B into C. This is its own inverse."""
    if l == 0:
        return
    if e == 0:
        r = l//2
        if r:
            c[:r] ^= mul(d[0], b[1:r+1]) ^ mul(bar(d[0]), b[:r])
        if l & 1:
            c[-1] ^= tr(mul(bar(d[0]), b[-1]))
        return
    # Vectorize over every independent term. At the real centre use a trace.
    h = 2*e+1
    rr = l//2
    for u in range(h+1):
        lo, hi = max(0, u-e-1), min(rr, l+u-e)
        if hi > lo:
            x = np.arange(lo, hi)+e+1-u
            v = b[np.minimum(x, l-x)]
            v[x > l//2] = bar(v[x > l//2])
            c[lo:hi] ^= mul(get(d, h, u), v)
    if l & 1:
        for u in range(max(0, (l+h)//2-l), e+1):
            c[-1] ^= tr(mul(d[u], get(b, l, (l+h)//2-u)))


def strip(f, a, n, e):
    h = 2*e+1
    l = n-h
    assert l >= 0 and a[e].all() and not a[:e].any()
    b = a[e:]
    d, c = f[:e+1], f[e+1:]
    if l:
        z = inv(b[0])
        for r in range(e+1):
            for u in range(max(0, r-l), r):
                d[r] ^= mul(d[u], get(b, l, r-u))
            d[r] = mul(z, d[r])
        middle(c, b, d, l, e)
    else:
        assert np.all(b[0] == 1)
    return b, c, d


def push(b, c, l, d):
    e = len(d)-1
    if not l:
        assert np.all(b[0] == 1) and not len(c)
        return d, (np.concatenate((empty(e, b.shape[1]), b)) if e else b)
    middle(c, b, d, l, e)
    # Stack segment [0^e, d] becomes the new outer coefficients.
    for r in range(e, -1, -1):
        d[r] = mul(d[r], b[0])
        for u in range(max(0, r-l), r):
            d[r] ^= mul(d[u], get(b, l, r-u))
    return np.concatenate((d, c)), (np.concatenate((empty(e, b.shape[1]), b)) if e else b)


def peel(t):
    """Split only where lanes disagree. A frame consumes the slots vacated
    by its own strip. Written as d_e,..,d_0,0^e it can be read from the right.
    Frame views and lane groups implement that parsing in the CPU simulator.
    """
    def descend(f, a, l, old, ids):
        while l:
            if a[0].all():
                e = 0
            else:
                runs = first(a)
                if np.any(runs != runs[0]):
                    for _, ix in groups(runs):
                        yield from descend(f[:, ix], a[:, ix], l,
                                           [v[:, ix] for v in old], ids[ix])
                    return
                e = int(runs[0])
            f, a, v = strip(f, a, l, e)
            old.append(v)
            l -= 2*e+1
        assert (f[0] == 1).all() and not len(a)
        yield ids, f, old
    yield from descend(*unpack(t), len(t)-1, [], np.arange(t.shape[1]))


def rebuild(f, stack):
    a = f[:0]
    l = 0
    for v in reversed(stack):
        f, a = push(f, a, l, v)
        l += 2*len(v)-1
    return pack(f, a, l)


def adjust(y, stack):
    # G(0)/F(0) is zero following a long jump or at the very start.
    # Otherwise y -> (d_prev*y+1)/d_prev. No stored ratio is required.
    if stack and len(stack[-1]) == 1:
        v = stack[-1][0]
        y[:] = mul(mul(y, v) ^ 1, inv(v))

# Normalized reciprocal coefficients through order four, expanded into
# monomials in u_j = f_j/f_0. Higher precision is never needed.
TERM = (((),), ((1,),), ((1, 1), (2,)), ((1, 1, 1), (3,)),
        ((1, 1, 1, 1), (1, 1, 2), (2, 2), (4,)))


def radix(n):
    p = 1
    while n//p > 4:
        p *= 2
    assert p <= 8
    return p


def small(f, i, r):
    # Independent batched check of the short, explicit formulas.
    one = np.ones_like(f[0])
    z = np.zeros_like(one)
    g = inv(f[0])
    x = [one] + [mul(g, get(f, i, k)) if k <= i else z for k in range(1, r+1)]
    y = [one]
    if r >= 1:
        u = x[1]
        y.append(u)
    if r >= 2:
        v = x[2]
        y.append(sq(u) ^ v)
    if r >= 3:
        y.append(mul(sq(u), u) ^ x[3])
    if r >= 4:
        y.append(sq(y[2]) ^ mul(sq(u), v) ^ x[4])
    return mul(g, np.stack(y))


def forecast(f, a, i, n):
    """Classical memoized contraction of the same coefficient expression
    as translate(). Work arrays are CPU values of the expression tree,
    not live words of the local translation. No S or G argument.
    """
    if not i:
        return np.zeros_like(f[0])
    p = radix(n)
    v = small(f, i, n//p)
    q = p
    # Contract A * F^(p-1) * (sum v_j t^j)^p at t^n, from the right.
    # This parenthesization is used for bulk numeric checks only.
    ff = expand(f, i)
    while q > 1:
        q //= 2
        r = n//q
        x = empty(r+1, f.shape[1])
        v = sq(v)
        for k in range(len(v)):
            h = min(r+1-2*k, i+1)
            x[2*k:2*k+h] ^= mul(ff[:h], v[k])
        v = x
    return xor(mul(expand(a, i-1), v[n+1-i:n+1][::-1]), axis=0)


@cache
def nodes(length):
    # z=0,..,length-1 in the base field; t=(z+theta)/(z+bar(theta)).
    L = inv(np.arange(length, dtype=T) ^ 4097)
    return L ^ 1, L


@cache
def basis(d, length):
    z, v = nodes(length)
    # Homogeneous f_X(z)=(z+bar(theta))^d F(t_z).
    u = np.ones_like(z)
    tt = [u]
    for _ in range(d):
        tt.append(mul(tt[-1], z))
        u = mul(u, inv(v))
    return mul(np.stack(tt), u)


def evaluate(p, d, length):
    # Host vectorization of public linear forms. Read only the folded input.
    mat = basis(d, length)
    y = empty(length, p.shape[1])
    for k in range(d+1):
        y ^= mul(mat[k, :, None], get(p, d, k))
    assert not tr(y).any()
    return y


@cache
def weights(length):
    # Barycentric coefficients for t^r in the homogeneous product. Column j
    # already includes (1+t_j)^(length-1). This whole table is public.
    z, v = nodes(length)
    poly = np.zeros(length+1, T)
    poly[0] = 1
    for k, x in enumerate(z):
        poly[1:k+2] ^= mul(poly[:k+1], x)
    u = np.ones_like(z)
    for k in range(1, length):
        u = mul(u, v)
    vmat = empty(length, length)
    vmat[-1] = 1
    den = np.ones_like(z)
    for k in range(length-2, -1, -1):
        vmat[k] = poly[length-1-k] ^ mul(z, vmat[k+1])
        den = mul(den, z) ^ vmat[k]
    eq(mul(z, vmat[0]), np.full_like(z, poly[-1]))
    ans = mul(vmat, mul(u, inv(den)))
    # Check every column denominator and two high-risk boundary monomials.
    eq(xor(mul(ans, inv(u)), axis=1), np.eye(length, dtype=T)[0])
    eq(xor(mul(ans, basis(length-1, length)[-1]), axis=1), np.eye(length, dtype=T)[-1])
    return ans


def frob(x, p):
    while p > 1:
        x = sq(x)
        p //= 2
    return x


@cache
def monomials(i, n):
    # A tuple (index, exponent, positive) is a source-controlled field
    # scaling. Repeated powers of two are folded into one linear Frobenius.
    p = radix(n)
    out = []
    for r in range(n//p+1):
        k = n-r*p
        if k >= p*i:
            continue
        for term in TERM[r]:
            if any(j0 > i for j0 in term):
                continue
            factors = Counter(term)
            factors[0] = len(term)+1
            scales = []
            for j0, a in sorted(factors.items()):
                for b in (1, 2, 4):
                    if a & b:
                        scales.append((j0, p*b, j0 == 0))
            out.append((k, tuple(scales)))
    return tuple(out)


def translate(y, f, a, i, n, literal=False):
    """y += [t^n] A/F. The single destination y is one unread K slot.
    literal=True executes every conjugation and its inverse. Host arrays
    across points in this test are independent evaluations of scalar taps.
    """
    if not literal:
        y ^= forecast(f, a, i, n)
        return
    if not i:
        return
    p = radix(n)
    length = p*i
    if p > 1:
        b = evaluate(f, i, length)
        v = evaluate(a, i-1, length)
        wt = weights(length)
    for k, scales in monomials(i, n):
        # If a numerator factor vanishes, skip this term's translation.
        use = np.ones(y.shape, bool)
        for t, power, forward in scales:
            x = frob(get(f, i, t), power)
            use &= x != 0
            x = np.where(x == 0, 1, x)
            y[:] = mul(y, x if forward else inv(x))
        if p == 1:
            y ^= get(a, i-1, k)*use
        else:
            # b and v are affine reads from disjoint rows. Use v as a
            # coordinate of A by a reversible public linear change of basis.
            # The nonzero replacement is harmless: b=0 kills the MAC.
            for u in (2, 4):
                if p > u:
                    z = frob(b, u)
                    v[:] = fm(v, np.where(z == 0, 1, z))
            t = fm(v, b)
            y ^= xor(mul(wt[k, :, None], t), axis=0)*use
            for u in (4, 2):
                if p > u:
                    z = frob(b, u)
                    v[:] = fm(v, fi[np.where(z == 0, 1, z)])
        for t, power, forward in reversed(scales):
            x = frob(get(f, i, t), power)
            x = np.where(x == 0, 1, x)
            y[:] = mul(y, inv(x) if forward else x)
    if p > 1:
        eq(v, evaluate(a, i-1, length))


def reciprocal_inplace(z, backwards=False):
    # R17 power_four principle. A unit, normalized in place, is raised
    # successively to 3, 5, 17, ... . Reverse the triangular maps in the
    # opposite order, not by assuming an intermediate is involutive.
    assert z[0].all()
    g = inv(z[0])
    if len(z) > 1:
        z[1:] = mul(g, z[1:])
    powers = tuple(p for p in (2, 4, 16) if p < len(z))
    for p in (powers[::-1] if backwards else powers):
        for r in (range(p, len(z)) if backwards else range(len(z)-1, p-1, -1)):
            for k in range(1, r//p+1):
                u = frob(z[k], p)
                z[r] ^= u if p*k == r else mul(u, z[r-p*k])
    z[0] = g
    if len(z) > 1:
        z[1:] = mul(g, z[1:])


def block(z, f, i, back=False):
    # z is the e+1 component beginning at the first nonzero error.
    # C = F^2 (S + A/F) and the earlier e errors vanish.
    if back:
        reciprocal_inplace(z, True)
    scale = sq(inv(f[0]) if back else f[0])
    for r in (range(len(z)) if back else range(len(z)-1, -1, -1)):
        if not back:
            z[r] = mul(z[r], scale)
        for k in range(1, min(i, r//2)+1):
            z[r] ^= mul(sq(get(f, i, k)), z[r-2*k])
        if back:
            z[r] = mul(z[r], scale)
    if not back:
        reciprocal_inplace(z)


def untwist(d):
    # Convert the low t coordinates of one homogeneous digit to R13 q.
    k = len(d)
    if k == 1:
        return d.copy()
    return enc(m.linear(m.chart(k, 2*k-1)[1], dec(d).reshape(2*k, -1)).reshape(k, 2, -1))


def stage(window, i, back=False, literal=False, witness=None):
    """A span 2 returned here always means two adjacent simple clocks.
    Even anchors only. At an even endpoint the last two blocks identify
    a paired inverse without an external flag. A failed trial restores
    the raw second slot from the new column using its zero discrepancy.
    """
    if not back:
        f, a = unpack(window[:i+1])
        suffix = window[i+1:]
        idx = np.arange(window.shape[1])
        for e in range(len(suffix)):
            u = suffix[e, idx].copy()
            translate(u, f[:, idx], a[:, idx], i, i+e, literal)
            suffix[e, idx] = u
            ids, idx = idx[u != 0], idx[u == 0]
            if len(ids):
                h = 2*e+1
                assert h <= len(suffix)
                d = suffix[e:h, ids]
                for r in range(1, e+1):
                    translate(d[r], f[:, ids], a[:, ids], i, i+e+r, literal)
                block(d, f[:, ids], i)
                if witness is not None:
                    witness(i, ids, d)
                probe = e == 0 and not i & 1 and i+1 < N
                if probe:
                    z = suffix[1, ids]
                    translate(z, f[:, ids], a[:, ids], i, i+1, literal)
                    z = mul(sq(d[0]), mul(sq(f[0, ids]), z)) ^ bar(d[0])
                for sel, root, stack in peel(window[:i+1, ids]):
                    if not probe:
                        window[:i+h+1, ids[sel]] = rebuild(root, stack+[d[:, sel]])
                        yield ids[sel], h
                        continue
                    v = z[sel]
                    adjust(v, stack)
                    for good, sub in groups((v != 0).astype(T)):
                        dst = ids[sel[sub]]
                        cols = [b[:, sub] for b in stack] + [d[:, sel[sub]]]
                        if good:
                            b = inv(v[sub])[None, :]
                            if witness is not None:
                                witness(i+1, dst, b)
                            cols.append(b)
                        p = rebuild(root[:, sub], cols)
                        window[:i+2+good, dst] = p
                        if not good:
                            # No extra remembered flag survives this branch.
                            y = v[sub]
                            assert not y.any()
                            translate(y, *unpack(p), i+1, i+1, literal)
                            window[i+2, dst] = y
                        yield dst, 1+good
            if len(idx) == 0:
                return
        if len(idx):
            assert not suffix[:, idx].any()
            yield idx, 0
    else:
        for ids, root, stack in peel(window[:i+1]):
            paired = not i & 1 and len(stack) >= 2 and len(stack[-1]) == len(stack[-2]) == 1
            if paired:
                b = stack.pop().copy()
                v = inv(b[0])
                if witness is not None:
                    witness(i-1, ids, b)
            d = stack.pop().copy()
            if paired:
                adjust(v, stack)
                v = mul(v ^ bar(d[0]), sq(inv(d[0])))
            p = rebuild(root, stack)
            e, l = len(d)-1, len(p)-1
            assert l+2*e+1+int(paired) == i
            f, a = unpack(p)
            window[:l+1, ids] = p
            if witness is not None:
                witness(l, ids, d)
            block(d, f, l, True)
            x = np.concatenate((d, mul(v, sq(inv(f[0])))[None, :])) if paired else np.concatenate((empty(e, len(ids)), d))
            for r in range(len(x)):
                translate(x[r], f, a, l, l+r, literal)
            window[l+1:i+1, ids] = x
            yield ids, i-l

def scalar_checks():
    # Test the literal folded schedule including b=0 and missing low factors.
    rng = np.random.default_rng(20261222)
    cases = 0
    hh = hashlib.sha256()
    for i in range(1, N):
        w = 5
        f = rng.integers(1, 1 << 24, size=(lowlen(i), w), dtype=T)
        a = rng.integers(0, 1 << 24, size=(lowlen(i-1), w), dtype=T)
        (a if i & 1 else f)[-1] &= B
        if len(f) > 1:
            f[1:, 0] = 0
        # F_X has a root at the base point z=0 in this lane.
        f[:, 1] = 0
        f[0, 1] = 1
        for _ in range(i):
            f[0, 1] = mul(f[0, 1], np.array(4096, T))
        assert not evaluate(f, i, 1)[0, 1]
        a[:, 2] = 0
        # Independent plain low-order series solve, test harness only.
        ref = empty(N, w)
        ref[:i] = expand(a, i-1)
        full = expand(f, i)
        for k in range(N):
            ref[k] = mul(ref[k], inv(full[0]))
            r = min(i, N-k-1)
            ref[k+1:k+1+r] ^= mul(full[1:r+1], ref[k])
        for n in range(i, N):
            y = rng.integers(0, 1 << 24, size=w, dtype=T)
            z = y.copy()
            translate(y, f, a, i, n, True)
            eq(y ^ z, ref[n])
            eq(forecast(f, a, i, n), ref[n])
            hh.update(y.astype('<u4').tobytes())
            cases += w
    return dict(seed=20261222, tested=cases, dimensions=N*(N-1)//2, vectors_per_dimension=w,
                literal_vs_division_and_fast=True, sha256=hh.hexdigest())


def chart_in(raw):
    return enc(m.linear(m.inputs()[0], raw).reshape(N, 2, -1))


def chart_out(v):
    return m.linear(m.inputs()[1], dec(v).reshape(70, -1))


def walk(raw, literal=False):
    # q and statistics here are write-only witnesses; none are read by stage.
    v = np.concatenate((np.ones((1, raw.shape[1]), T), chart_in(raw)))
    q = empty(N, raw.shape[1])
    pos = np.zeros(raw.shape[1], T)
    hist = Counter()
    for i in range(N):
        idx = np.flatnonzero(pos == i)
        if not len(idx):
            continue
        def emit(l, sel, d):
            e = len(d)-1
            q[l+e:l+2*e+1, idx[sel]] = untwist(d)
        w = v[:, idx]
        for ids, h in stage(w, i, False, literal, emit):
            if h:
                hist[1 if h == 2 else h] += len(ids)*(2 if h == 2 else 1)
                pos[idx[ids]] += h
        v[:, idx] = w
    eq(pos, N-first(v[::-1]))
    return v, q, pos, hist


def rewind(state, literal=False):
    # There is no degree or saved control input. The final live K slot is F0.
    v = state.copy()
    pos = N-first(v[::-1])
    assert (pos >= 0).all()
    q = empty(N, v.shape[1])
    hist = Counter()
    for i, ids in groups(pos):
        f, a = unpack(v[:i+1, ids])
        assert not v[i+1:, ids].any()
        for n in range(i, N):
            u = v[n+1, ids]
            translate(u, f, a, i, n, literal)
            v[n+1, ids] = u
    for i in range(N, 0, -1):
        idx = np.flatnonzero(pos == i)
        if not len(idx):
            continue
        def emit(l, sel, d):
            e = len(d)-1
            q[l+e:l+2*e+1, idx[sel]] = untwist(d)
        w = v[:i+1, idx]
        for ids, h in stage(w, i, True, literal, emit):
            hist[1 if h == 2 else h] += len(ids)*(2 if h == 2 else 1)
            pos[idx[ids]] -= h
        v[:i+1, idx] = w
    assert not pos.any() and (v[0] == 1).all()
    return chart_out(v[1:]), q, hist


def recalc_column(q):
    # Independent first column comparator using the full t coefficients.
    # This checker is outside the algorithm. It has no access to the state.
    out = empty(N+1, q.shape[1])
    f = empty(N+1, q.shape[1])
    a = empty(N, q.shape[1])
    f[0] = 1
    used = np.zeros(q.shape[1], T)
    cursor = np.zeros_like(used)
    for k in range(N):
        ids = np.flatnonzero(cursor == k)
        if not len(ids):
            continue
        for e, sel in groups(first(q[k:, ids])):
            idx = ids[sel]
            if e == N-k:
                continue
            h = 2*e+1
            end = k+h
            assert end <= N
            cursor[idx] = end
            used[idx] = end
    for n, ids in groups(used):
        # Read the q tape backwards after locating its block boundaries.
        cursor[ids] = 0
    events = []
    for k in range(N):
        ids = np.flatnonzero(cursor == k)
        if not len(ids):
            continue
        for e, sel in groups(first(q[k:, ids])):
            if e < N-k:
                idx = ids[sel]
                events.append((k, e, idx))
                cursor[idx] = k+2*e+1
    for k, e, idx in reversed(events):
        h = 2*e+1
        # Earlier code uses the q chart; convert it independently to t.
        d = q[k+e:k+h, idx]
        if e:
            d = enc(m.linear(m.chart(e+1, h)[0], dec(d).reshape(h+1, -1)).reshape(e+1, 2, -1))
        d = expand(d, h)
        for l, sub in groups(used[idx]-k-h):
            ids = idx[sub]
            old = f[:l+1, ids]
            y = empty(l+h+1, len(ids))
            y[e+1:e+1+l] = a[:l, ids]
            for t in range(h+1):
                y[t:t+l+1] ^= mul(d[t, sub], old)
            f[:l+h+1, ids] = y
            a[:l+h, ids] = 0
            a[e:e+l+1, ids] = old
    for n, ids in groups(used):
        u, v = f[:n+1, ids], a[:n, ids]
        eq(u, bar(u[::-1]))
        eq(v, bar(v[::-1]))
        out[:n+1, ids] = pack(u[:lowlen(n)], v[:lowlen(n-1)], n)
    return out


def words(v):
    return dec(v).reshape(len(v)*2, -1)


def cohort(tag, src, known):
    hashes = {k:hashlib.sha256() for k in ('raw', 'tape', 'folded71', 'restored')}
    hist, degrees, stats = Counter(), Counter(), Counter()
    checks = Counter()
    for lo in range(0, len(src), 4096):
        raw = src[lo:lo+4096, :70].T.astype(T)
        state, q, pos, h = walk(raw)
        orig, q2, h2 = rewind(state)
        eq(q2, q)
        eq(orig, raw)
        assert h == h2
        if tag != 'weighted' or lo == 0:
            eq(state, recalc_column(q))
            checks['independent_full_column'] += len(pos)
        if tag == 'weighted' and lo % 20480 == 0:
            print('weighted completed', lo+len(pos), flush=True)
        if not lo:
            chosen = np.arange(min(4, len(pos)))
            if tag == 'synthetic':
                # Include one of each non-simple initial length and combinations.
                chosen = np.unique(np.concatenate([chosen, np.array(
                    [np.flatnonzero(first(q) == e)[0] for e in np.unique(first(q))])]))
            if tag == 'directed':
                chosen = np.unique(np.r_[chosen, np.flatnonzero((q!=0).sum(axis=0) < pos)[:12]])
            v, qt, _, _ = walk(raw[:, chosen], True)
            eq(v, state[:, chosen])
            eq(qt, q[:, chosen])
            true_raw, qt2, _ = rewind(v, True)
            eq(qt2, qt)
            eq(true_raw, raw[:, chosen])
            checks['literal_interpolation_full_walk'] += len(chosen)
        assert (state[0] <= B).all()
        w = np.vstack((state[0], words(state[1:])))
        for k, x in [('raw', raw), ('tape', words(q)), ('folded71', w), ('restored', orig)]:
            hashes[k].update(j.canonical_bytes(x))
        hist.update(h)
        degrees.update(map(int, pos))
        stats.update(ledger_batch(q, pos))
    digest = {k:v.hexdigest() for k,v in hashes.items()}
    for k in ('raw', 'tape', 'restored'):
        assert digest[k] == known['hashes'][k], (tag, k, digest[k])
    assert m.summary(hist) == known['histogram'], (tag, hist)
    assert sum(k*v for k,v in hist.items()) == sum(k*v for k,v in degrees.items())
    print('VERIFIED', tag, len(src), m.summary(hist), dict(checks), flush=True)
    return dict(rows=len(src), hashes=digest, full_reversal=len(src), degrees=m.summary(degrees),
                histogram=m.summary(hist), comparisons=dict(checks), R13_odd_hash_match=True,
                errors=0, word_ledger_both_directions=dict(sorted(stats.items())))

def plus(c, a, n=1):
    for k,v in a.items():
        c[k] += n*v
    return c


@cache
def translation_count(i, n):
    # Counts of scalar reversible arithmetic instructions, excluding public
    # linear basis work. All guarded instructions are charged even on zeros.
    c = Counter()
    p = radix(n)
    for k, s in monomials(i, n):
        c['K_scale'] += len(s)
        c['K_div'] += len(s)
        c['monomial_guard'] += 1
        if p > 1:
            w = p*i  # rectangular schedule, even if a public weight is zero
            c['base_MAC'] += w
            c['base_scale_nonzero'] += w*(p.bit_length()-2)
            c['base_div_nonzero'] += w*(p.bit_length()-2)
        else:
            c['K_masked_xor'] += 1
    return c


@cache
def pair_count(l, e):
    """Both the strip and its inverse, for remainder degree l."""
    c = Counter()
    if not l:
        return c
    h = 2*e+1
    head = sum(min(r, l) for r in range(e+1))
    body = sum(min(h, e+1+r)-max(0, e+1+r-l)+1 for r in range(l//2))
    ctr = e+1-max(0, (l+h)//2-l) if l & 1 else 0
    c['K_MAC'] = 2*(head+body)
    c['K_trace_MAC'] = 2*ctr
    c['K_div'] = e+1
    c['K_scale'] = e+1
    return c


@cache
def block_count(i, e):
    # One C triangular map and its inverse plus the reciprocal both ways.
    c = Counter(K_scale=3*e+1, K_div=3*e+1, K_reciprocal=2)
    c['K_MAC'] = 2*sum(min(i, r//2) for r in range(e+1))
    for p in (2, 4, 16):
        for r in range(p, e+1):
            c['K_MAC'] += 2*((r-1)//p)
            if r%p == 0:
                c['K_frob_xor'] += 2
    return c


def column_count(prefix, pos, h, paired):
    c = Counter()
    for start, k in prefix:
        plus(c, pair_count(pos-start-k, k//2))
        plus(c, pair_count(pos+h-start-k, k//2))
    if paired:
        plus(c, pair_count(1, 0))
    return c


def pair_extra(prefix, i, paired):
    # The forward trial costs one translation, two scales and the
    # last-digit correction. Rejected trials need the direct refill.
    c = Counter(pair_probe=1)
    plus(c, translation_count(i, i+1), 2 if paired else 1)
    c['K_scale'] += 2
    if paired:
        c['K_div'] += 2
        c['K_reciprocal'] += 2
        c['pair_accept'] += 1
    else:
        plus(c, translation_count(i+1, i+1))
        c['pair_zero'] += 1
    if prefix and prefix[-1][1] == 1:
        c['K_scale'] += 2 if paired else 1
        c['K_div'] += 2 if paired else 1
    return c


@cache
def path_count(spans):
    """Both arithmetic directions for the actual group and gap schedule."""
    pos, k = 0, 0
    prefix = []
    c = Counter()
    while k < len(spans):
        h = spans[k]
        probe = h == 1 and not pos & 1 and pos+1 < N
        paired = probe and k+1 < len(spans) and spans[k+1] == 1
        plus(c, block_count(pos, h//2))
        for r in range(pos, pos+h):
            plus(c, translation_count(pos, r), 2)
        if probe:
            plus(c, pair_extra(prefix, pos, paired))
        plus(c, column_count(prefix, pos, h+int(paired), paired))
        prefix.append((pos,h))
        if paired:
            prefix.append((pos+1,1))
        pos += h+int(paired)
        k += 1+int(paired)
    for r in range(pos, N):
        plus(c, translation_count(pos, r), 2)
    return c

def ledger_batch(q, pos):
    counts = Counter()
    ordinary = (q != 0).sum(axis=0) == pos
    for i, ids in groups(pos[ordinary]):
        plus(counts, path_count((1,)*i), len(ids))
    for col in np.flatnonzero(~ordinary):
        spans = []
        cursor = 0
        while cursor < pos[col]:
            e = int(np.flatnonzero(q[cursor:, col])[0])
            spans.append(2*e+1)
            cursor += 2*e+1
        assert cursor == pos[col]
        plus(counts, path_count(tuple(spans)))
    return counts


def ledger():
    rows = []
    terms, column, scalar = Counter(), Counter(), Counter()
    for i in range(0, N, 2):
        paired = i+1 < N
        pre = [(r, 1) for r in range(i)]
        a = translation_count(i, i).copy()
        if paired:
            plus(a, translation_count(i, i+1))
        b = column_count(pre, i, 1+int(paired), paired)
        expected = 2 if i==0 else i*i+3*i+1 if paired else i*i+2*i-1
        assert sum(b.values()) == 2*expected
        plus(column, b)
        plus(scalar, a)
        plus(terms, b)
        plus(terms, translation_count(i, i), 2)
        plus(terms, block_count(i, 0))
        if paired:
            plus(terms, pair_extra(pre, i, True))
        rows.append(dict(i=i, span=1+int(paired), translation_one_way=dict(a),
                         column_both_directions=dict(b)))
    assert terms == path_count((1,)*N)
    assert sum(column.values()) == 2*8041
    return dict(model='charged scalar instructions, not gates. Every scheduled guarded arithmetic tap is charged even when inactive.',
                data_in_GF4096=70, data_plus_center_GF4096=71, terminal_degree_input=False,
                K='quadratic field. K_scale x:=ax, K_div x:=x/a, K_MAC x+=ab, K_trace_MAC x+=Tr(ab), K_reciprocal x:=1/x.',
                base='base_MAC deposits a public multiple of a base-field product into a K slot. Nonzero scales and divisions replace a zero factor by 1. K_masked_xor is a conditional affine deposit.',
                guards='one monomial_guard per term. Its conjunction is reused at all evaluation points. pair_probe, pair_accept and pair_zero count branch events only.',
                excluded=['public linear basis changes and reads including Frobenius powers',
                          'routing, branch detection, parsing, coherently controlling arithmetic, moving slots and permutations',
                          'implementation scratch, reversible realization of scalar operations, gate cleanup and HMR signs'],
                regular_column_one_direction=8041, single_step_column_one_direction=14841,
                regular_translations_one_direction=dict(sorted(scalar.items())),
                regular_both_directions=dict(sorted(terms.items())), regular_by_group=rows,
                formula='one simple at i>=1 uses i*i+2*i-1 column instructions. Paired starts i=0,2,...,32 use 2 at zero and i*i+3*i+1 otherwise, followed by the last single at 34.')

def main():
    known = json.loads((LAB/'free_width_arch_13'/'receipts'/'odd.json').read_text('utf-8-sig'))['VERIFIED']['cohorts']
    d = j.data6()
    assert not d.flags.writeable
    arithmetic = ledger()
    probes = scalar_checks()
    print('VERIFIED literal powers and public interpolation', probes, flush=True)
    results = {}
    for tag in ('historical', 'directed', 'missed_draws', 'synthetic', 'weighted'):
        source = (m.missed().T if tag == 'missed_draws' else m.synthetic().T if tag == 'synthetic'
                  else d[j.COHORTS[tag]])
        results[tag] = cohort(tag, source, known[tag])
    total = sum(v['rows'] for v in results.values())
    assert total == 103732 and results['weighted']['rows'] == 102400
    assert set(map(int, results['synthetic']['histogram'])) == set(range(1, N+1, 2))
    verified = dict(license='Apache-2.0', benchmark='fixed public Google VQCC DQI Reed-Solomon bounded distance only',
                    input='70 moments only', output='one GF4096 centre and 35 K slots, folded F,A then zeros',
                    interface='A stores F*S mod t^ceil(i/2) with its one base-field centre when present. No second persistent polynomial.',
                    reversal='read degree from last nonzero slot, untranslate suffix, remove last block repeatedly, reverse the linear chart',
                    numeric_scope='The scalar schedule uses only the folded column, unread target and reversible word instructions. NumPy memoizes expression trees, reflects coefficients and batches lanes. The tape is an output-only observer.',
                    data='R11 fold.j data6, R14 max_foldjet charts and prescribed synthetic/rare moments. R13 odd.json hashes checked after each independent bidirectional walk.',
                    cohorts=results, total=total, scalar=probes, ledger=arithmetic, no_degree_supplied=True)
    projected = dict(build=False, new_score=None, net_saving=None, exact_T=None, exact_Q=None,
                     HMR=None, full_score=False, linear_complete_clock=False,
                     limits=['For n<=34 the direct translation uses p<=8 and at most ten short monomials. The cutoff is fixed, not an asymptotic result.',
                             'The paired edit trades two stack visits for one and remains quadratic per pair.',
                             'No physical routing, measurement signs, coherent controller, or gate cost.'])
    handoff = dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
                   exact_T=None, exact_Q=None, HMR=None, full_score=False, input=verified['input'], output=verified['output'],
                   technique='Conjugate folded A, constant-size dyadic reciprocal and base field interpolation, paired discrepancies and self-delimiting strip and push',
                   cohort_rows={k:v['rows'] for k,v in results.items()}, inverse_errors=0,
                   weighted_tape_sha256=results['weighted']['hashes']['tape'], direct_checks=probes,
                   regular_both_directions=arithmetic['regular_both_directions'], regular_column_one_direction=8041,
                   projected=projected, runner=r'python -I -B ..\guard.py check.py')
    for name,payload in [('receipt.json',dict(VERIFIED=verified, PROJECTED=projected)), ('handoff.json',handoff)]:
        Path(name).write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()






