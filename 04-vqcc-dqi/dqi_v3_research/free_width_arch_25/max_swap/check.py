# SPDX-License-Identifier: Apache-2.0
r"""Fixed public Google VQCC DQI. Reversible word maps on the R24 S3 port.
Run under the prescribed CPU prefix with python -I -B ..\guard.py check.py.
Every record boundary below is a word boundary. CPU vectorization, branching
and reference temporaries do not measure quantum workspace.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / 'free_width_arch_11' / 'chair'))
import fold as j  # Apache-2.0, shared arithmetic, independent SJS^T, frame, maps

M, sq, I, root = j.mul, j.sq, j.I, j.ref.sqrt_table
Z = np.int32
DELTA = 2048
KAPPA = int(root[DELTA])
N = 18
Q = [DELTA, 1, 1]


def zero(*shape):
    return np.zeros(shape, Z)


def equal(x, y):
    if not np.array_equal(x, y):
        raise AssertionError((np.shape(x), np.shape(y), np.argwhere(x != y)[:3].tolist()))


def groups(xx):
    for k in np.unique(xx):
        yield int(k), np.flatnonzero(xx == k)


def hist(v):
    return {str(k): int(n) for k, n in zip(*np.unique(v, return_counts=True))}


def digest(arr):
    return hashlib.sha256(j.canonical_bytes(arr)).hexdigest()


def mono_mul(x, y):
    if len(x) < len(y):
        x, y = y, x
    out = zero(len(x) + len(y) - 1, x.shape[-1])
    for h, row in enumerate(y):
        out[h:h+len(x)] ^= M(row, x)
    return out


def qtimes(x):
    out = zero(len(x)+2, x.shape[-1])
    out[2:] = x
    out[1:-1] ^= x
    out[:-2] ^= M(DELTA, x)
    return out


@cache
def qpow(n):
    v = np.ones((1, 1), Z)
    for _ in range(n):
        v = qtimes(v)
    return v


def grid(x):
    """Public shear to interleaved q^i, X*q^i coefficients."""
    v = x.copy()
    for lo in range(0, len(x)-2, 2):
        for i in range(len(x)-1, lo+1, -1):
            v[i-1] ^= v[i]
            v[i-2] ^= M(DELTA, v[i])
    return v


def unpack(v):
    x = v.copy()
    for lo in reversed(range(0, len(v)-2, 2)):
        for i in range(lo+2, len(v)):
            x[i-2] ^= M(DELTA, x[i])
            x[i-1] ^= x[i]
    return x


def kmul(x, y):
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    p = M(a, c)
    return np.stack((p ^ M(DELTA, M(b, d)), p ^ M(a ^ b, c ^ d)), axis=-2)


def kinv(x):
    a, b = x
    z = sq(a) ^ M(a, b) ^ M(DELTA, sq(b))
    assert z.all()
    return M(np.stack((a ^ b, b)), I[z])


def ksquare(x):
    t = sq(x[..., 1, :])
    return np.stack((sq(x[..., 0, :]) ^ M(DELTA, t), t), axis=-2)


def pair0(x):
    if len(x) > 1:
        return x[:2]
    return np.vstack((x, zero(1, x.shape[1])))


def tail_add(out, f, u):
    """out += floor(f*u/q), u has degree at most one, in q coordinates."""
    m = len(f)-1
    assert len(out) == m
    if not m:
        return
    a, b = u
    out[::2] ^= M(b, f[1::2])
    if m > 1:
        v = out[:-1]
        v[::2] ^= M(a, f[2::2])
        t = M(b, f[3::2])
        v[:2*len(t):2] ^= M(DELTA, t)
        out[1::2] ^= M(b, f[2::2])
        out[1:1+2*len(t):2] ^= M(a ^ b, f[3::2])


# One shrinking record. At a cut it is [completed digits, F(n+1), G(n)].
# Each block has e zero pairs followed by e+1 pairs for a unit digit.
# The q-block skeleton is R13/odd and R16/DERIVATION. The free scalar,
# marked lift, reciprocal orientation and reversible series cut are local.
def shrink(v, e):
    n = (len(v)-1)//2
    m = n-2*e-1
    assert m >= 0 and not v[n+1:n+1+2*e].any()
    f = v[n+1+2*e:]
    unit = pair0(f)
    ux = kinv(unit)
    for p in range(0, 2*e+2, 2):
        u = kmul(v[p:p+2], ux)
        v[p:p+2] = u
        tail_add(v[p+2:p+2+m], f, u)
    assert v[:2].any(0).all()
    # [digit, residual, zeros, f] -> [zeros, digit, f, residual]
    return np.vstack((v[n+1:n+1+2*e], v[:2*e+2], f, v[2*e+2:n+1]))


def grow(v, m, e):
    # [F(m+1), G(m), zeros, digit] -> [digit, G, zeros, F], then undo.
    n = m + 2*e + 1
    assert len(v) == 2*n+1
    h = 2*m+1
    assert not v[h:h+2*e].any() and v[h+2*e:h+2*e+2].any(0).all()
    v = np.vstack((v[h+2*e:], v[m+1:h], v[h:h+2*e], v[:m+1]))
    f = v[n+1+2*e:]
    unit = pair0(f)
    for p in range(2*e, -1, -2):
        u = v[p:p+2]
        tail_add(v[p+2:p+2+m], f, u)
        u[:] = kmul(unit, u)
    return v


def digit_order(x):
    h = j.first(x)
    assert (h < len(x)).all()
    return h//2


def strip(c, g):
    """Reduced degree n=deg c. The final scalar need not equal one."""
    n = len(g)
    assert len(c) == n+1 and c[-1].all()
    v = np.vstack((grid(c), grid(g)))
    assert v[:2].any(0).all()
    pos = zero(len(c[0]))
    for used in range(n):
        ids = np.flatnonzero(pos == used)
        if not len(ids):
            continue
        i = 2*used
        for e, sel in groups(digit_order(v[i+n-used+1:, ids])):
            take = ids[sel]
            v[i:, take] = shrink(v[i:, take], e)
            pos[take] += 2*e+1
    assert (pos == n).all() and v[-1].all()
    return v


def scale_tape(t, undo=False):
    """Consume [digits,lambda]. Counter parity determines every scale.
    A reversed product of odd blocks has parity n. The terminal scalar
    becomes lambda^((-1)^n). The digit order in memory stays unchanged.
    """
    n = (len(t)-1)//2
    if undo and n % 2:
        t[-1] = I[t[-1]]
    z = sq(t[-1])
    zi = I[z]
    pos = zero(len(z))
    for k in range(n):
        ids = np.flatnonzero(pos == k)
        if not len(ids):
            continue
        u = z if ((n-k) % 2 == 1) != undo else zi
        for e, sel in groups(digit_order(t[2*k:-1, ids])):
            v = ids[sel]
            h = 2*e+1
            r = slice(2*(k+e), 2*(k+h))
            t[r, v] = M(u[v], t[r, v])
            pos[v] += h
    if not undo and n % 2:
        t[-1] = I[t[-1]]
    assert (pos == n).all()
    return t


def build_reverse(t):
    n = (len(t)-1)//2
    v = np.roll(t, 1, axis=0)
    pos = zero(len(v[0]))
    for m in range(n):
        ids = np.flatnonzero(pos == m)
        if not len(ids):
            continue
        for e, sel in groups(digit_order(v[2*m+1:, ids])):
            take = ids[sel]
            width = 2*(m+2*e+1)+1
            assert width <= len(v)
            v[:width, take] = grow(v[:width, take], m, e)
            pos[take] += 2*e+1
    assert (pos == n).all()
    return unpack(v[:n+1]), unpack(v[n+1:])


def reverse_blocks(t):
    # CPU vectorization of an in-record permutation. A serial realization
    # rotates the first of the remaining blocks past the others, repeatedly.
    # The number of completed words bounds each rotation. No literal block
    # lengths are carried into the inverse (parse from the new front).
    n = (len(t)-1)//2
    pos = zero(len(t[0]))
    out = np.empty_like(t)
    out[-1] = t[-1]
    for k in range(n):
        ids = np.flatnonzero(pos == k)
        if not len(ids):
            continue
        for e, sel in groups(digit_order(t[2*k:-1, ids])):
            take = ids[sel]
            h = 2*e+1
            out[2*(n-k-h):2*(n-k), take] = t[2*k:2*(k+h), take]
            pos[take] += h
    assert (pos == n).all()
    return out


def swap(c, b):
    # This map needs neither the degree of the OTHER row nor an input scalar.
    return build_reverse(scale_tape(strip(c, b)))


def qstep(c, v, undo):
    """One invertible multiplication by q modulo c, in monomial coordinates.
    If q v = c t + y, deg t<2, then t = y/c mod q.
    """
    if undo:
        a = kmul(grid(np.vstack((v, zero(1, len(v[0])))))[:2], kinv(grid(c)[:2]))
        w = mono_mul(c, a)
        w[:len(v)] ^= v
        g = grid(w)
        assert not g[:2].any()
        return unpack(g[2:])
    w = qtimes(v)
    ci = I[c[-1]]
    for k in (1, 0):
        w[k:k+len(c)] ^= M(c, M(w[k+len(c)-1], ci))
    assert not w[-2:].any()
    return w[:-2]


def literal(c, x, s, undo=False):
    """Specified short r of degree <d. The branch tag s stays live."""
    if undo:
        for _ in range(s):
            x = qstep(c, x, True)
    u, y = swap(c, x)
    if not undo:
        for _ in range(s):
            y = qstep(u, y, False)
    return u, y


def compose(a, b):
    c = zero(19, len(a[0]))
    c[:18] = a ^ M(KAPPA, b)
    c[1:] ^= b
    return c


def split_d(d):
    x = root[d]
    return compose(x[::2], x[1::2]), x[1::2]


def join_d(c, b):
    equal(c[18], b[17])
    a = c[:18] ^ M(KAPPA, b)
    a[1:] ^= b[:-1]
    v = zero(36, len(b[0]))
    v[::2], v[1::2] = sq(a), sq(b)
    return v


def lift(c, b):
    # Keep C = X^s c, change only B. The marker is in the leading value.
    equal(c[-1], b[-1])
    g = np.zeros_like(b)
    s = np.minimum(j.first(c), j.first(b))
    for k, ix in groups(s):
        g[:18-k, ix] = b[k:, ix]
        if k:
            change = ix[g[0, ix] == 0]
            if len(change):
                g[:19-k, change] ^= M(2, c[k:, change])
    assert np.all((c[0] != 0) | (g[0] != 0))
    return g


def unlift(c, g):
    deg = 17-j.first(g[::-1])
    head = g[deg, np.arange(len(deg))]
    marked = head != c[18]
    equal(head[marked], M(2, c[18, marked]))
    s = 17 - deg + marked.astype(Z)
    assert (s <= 17).all()
    b = zero(18, len(s))
    for k, ix in groups(s):
        u = g[:, ix].copy()
        if k:
            loc = np.flatnonzero(marked[ix])
            u[:19-k, loc] ^= M(2, c[k:, ix[loc]])
            assert not u[18-k:].any()
        b[k:, ix] = u[:18-k]
    equal(s, np.minimum(j.first(c), j.first(b)))
    return b


def chart(u):
    # q=t and X=theta+t+t^2+t^4+..., theta^2+theta=2048. Self inverse.
    x = u.reshape(-1, 2, u.shape[1])
    for step in (1, 2, 4, 8, 16):
        if step >= len(x):
            break
        x[step:, 0] ^= x[:-step, 1]
    return x


def invert_series(u):
    """Reciprocal of a unit on exactly its occupied positions.
    R17 power map on an unweighted local parameter, to at most 18 places.
    """
    x = chart(u)
    assert 1 <= len(x) <= 18
    x[0] = kinv(x[0])
    if len(x) > 1:
        x[1:] = kmul(x[1:], x[0])
        for p in (2, 4, 16):
            if p >= len(x):
                break
            # This triangular shear is valid in descending order. Power
            # columns are recomputable linear maps, vectorized on CPU.
            v = x[1:(len(x)-1)//p+1]
            for _ in range(p.bit_length()-1):
                v = ksquare(v)
            for i in range(len(x)-1, p-1, -1):
                k, tail = divmod(i, p)
                if tail == 0:
                    x[i] ^= v[k-1]
                    k -= 1
                if k:
                    x[i] ^= np.bitwise_xor.reduce(kmul(x[i-p:0:-p], v[:k]), axis=0)
        x[1:] = kmul(x[1:], x[0])
    chart(u)


def ratio_front(v, m, e):
    """[H_m, 0^e, digit] -> [0^e, (digit + q^(e+1) H_m)^-1]."""
    u = np.roll(v, -2*m, axis=0)
    assert not u[:2*e].any()
    invert_series(u[2*e:])
    return u


def ratio_cut(c, g):
    """Instead of reconstructing (C,R), overwrite it with (lambda,R/C mod q^18)."""
    t = scale_tape(strip(c, g))
    n = len(g)
    pos = zero(len(g[0]))
    for m in range(n):
        ids = np.flatnonzero(pos == m)
        if not len(ids):
            continue
        for e, sel in groups(digit_order(t[2*m:-1, ids])):
            take = ids[sel]
            width = 2*(m+2*e+1)
            assert width < len(t)
            t[:width, take] = ratio_front(t[:width, take], m, e)
            pos[take] += 2*e+1
    assert (pos == n).all()
    return t


def from_ratio(t):
    # No tape, degree, c or input-specific constant besides this record.
    n = (len(t)-1)//2
    v = t.copy()
    pos = np.full(len(v[0]), n, Z)
    for k in range(n, 0, -1):
        ids = np.flatnonzero(pos == k)
        if not len(ids):
            continue
        for e, sel in groups(digit_order(v[:2*k, ids])):
            take = ids[sel]
            h = 2*e+1
            assert h <= k
            w = v[2*e:2*k, take]
            invert_series(w)
            v[2*e:2*k, take] = w
            v[:2*k, take] = np.roll(v[:2*k, take], -2*h, axis=0)
            pos[take] -= h
    assert not pos.any()
    return build_reverse(reverse_blocks(scale_tape(v, undo=True)))


def sigma(t):
    # Low 17 places only. Read X*q^16 after each multiplication by X.
    u = t[:34:2].copy()
    v = t[1:34:2].copy()
    out = zero(33, t.shape[1])
    for i in range(33):
        out[i] = v[-1]
        z = M(DELTA, v)
        z[1:] ^= v[:-1]
        u, v = z, v ^ u
    return out


def hankel(t, x):
    # A reversible XOR into a separate bank. The 34 initially empty
    # destination words are NOT claimed free nor hidden in the 37-word cut.
    a = sigma(t)
    y = np.zeros_like(x)
    for p in range(17):
        y[:17] ^= M(a[p:p+17], x[17+p])
        y[17:] ^= M(a[p:p+17], x[p])
    return y


def prep(d, p):
    c, b = split_d(d)
    w = root[p]
    top = M(w[-1], I[c[-1]])
    x = np.vstack((w[:34:2] ^ M(top, b[:-1]), w[1:34:2]))
    return c, b, x, top


def sjs(d, y):
    x = root[d]
    u, v = j.apply_pair(x[::2], x[1::2], y[17:], y[:17])
    return np.vstack((u, v))


def put_l(y, top):
    l = zero(35, len(top))
    l[:34:2], l[1:34:2], l[34] = y[:17], y[17:], top
    return l


def rotate_payload(d, y, undo=False):
    # The unshifted product starts the active answer at 0. Rotate both
    # halves when D has already returned, so the low s words are free.
    a = y.reshape(2, 17, -1)
    out = np.empty_like(a)
    for k, ids in groups(j.first(d)//2):
        out[:, :, ids] = np.roll(a[:, :, ids], -k if undo else k, axis=1)
    return out.reshape(34, -1)


def forward(d, p):
    c, b, x, top = prep(d, p)
    t = ratio_cut(c, lift(c, b))
    y = hankel(t, x)
    cc, g = from_ratio(t)
    dd = join_d(cc, unlift(cc, g))
    y = rotate_payload(dd, y)
    assert not (x ^ sjs(dd, y)).any()
    l = put_l(y, top)
    return dd, j.dw.apply(dd, l), l, t


def backward(d, k):
    # Rebuild x into the empty bank with SJS^T, then erase y by computing
    # the ratio again. No prefix, pivot history or cached ratio enters.
    a = root[d[::-1]]
    z = root[k[::-1]]
    y0 = j.ag.solve(z[:34], a, 34)
    x0 = np.vstack((y0[::2], y0[1::2]))
    top = z[-1] ^ np.bitwise_xor.reduce(M(a[1:34:2][::-1], y0[1::2]), axis=0)
    x = sjs(d, x0)
    z0 = rotate_payload(d, x0, True)
    c, b = split_d(d)
    t = ratio_cut(c, lift(c, b))
    assert not (z0 ^ hankel(t, x)).any()
    cc, g = from_ratio(t)
    bb = unlift(cc, g)
    dd = join_d(cc, bb)
    p = zero(35, len(top))
    p[:34:2] = sq(x[:17] ^ M(bb[:17], top))
    p[1:34:2] = sq(x[17:])
    p[-1] = sq(M(bb[-1], top))
    return dd, p, put_l(x0, top), t


def audit(c, b, t, verify_literal=True):
    """Fresh checks of the twists and both directions, outside the two-bank run."""
    s = np.minimum(j.first(c), j.first(b))
    g = lift(c, b)
    equal(unlift(c, g), b)
    raw = strip(c, g)
    scale = raw[-1]
    equal(t[-1], scale)
    cc, r = build_reverse(scale_tape(raw.copy()))
    equal(cc, c)
    c2, g2 = swap(cc, r)
    equal(c2, c)
    equal(g2, g)
    equal(unlift(c2, g2), b)
    full = mono_mul(g, r)
    full ^= qpow(17)
    assert not j.rem(full, c).any()
    z = mono_mul(c, unpack(t[:-1]))
    z[:18] ^= r
    assert not grid(z)[:36].any()
    short = np.zeros_like(b)
    for k, ids in groups(s):
        d = N-k
        a, u = c[k:, ids], b[k:, ids]
        short[:d, ids] = j.rem(r[:, ids], a)
        cert = np.broadcast_to(qpow(17), (35, len(ids))).copy()
        cert[:2*d-1] ^= mono_mul(u, short[:d, ids])
        assert not j.rem(cert, a).any()
        if verify_literal:
            ac, av = literal(a, u, k)
            equal(ac, a)
            equal(av, short[:d, ids])
            a2, u2 = literal(ac, av, k, True)
            equal(a2, a)
            equal(u2, u)
    return s, r, short, raw


def affine(*chunks):
    """Incremental binary rank modulo a free constant on the same samples."""
    n = chunks[0].shape[1]
    pivots = [0]*n
    def add(v):
        while v:
            k = v.bit_length()-1
            if pivots[k] == 0:
                pivots[k] = v
                return 1
            v ^= pivots[k]
        return 0
    add((1 << n)-1)
    res = []
    for x in chunks:
        z = np.asarray(x, dtype='<u2', order='C')
        b = np.unpackbits(z.view(np.uint8).reshape(len(x), n, 2), axis=-1, bitorder='little')
        y = np.packbits(b[:, :, :12].transpose(0, 2, 1), axis=-1, bitorder='little')
        res.append(sum(add(int.from_bytes(row, 'little')) for row in y.reshape(12*len(x), -1)))
    return res


def cut(d, k, r, short, t):
    c, b = split_d(d)
    dk = np.vstack((d, k))
    crk = np.vstack((c, r, k))
    tk = np.vstack((t, k))
    points = eval_at(d, np.arange(1, 4, dtype=Z)[:, None])
    result = dict(sample='last 2048 weighted', DK_SHA256=digest(dk),
                  DK_then_short_r=affine(dk, short), DK_then_R=affine(dk, r),
                  CRK_then_B=affine(crk, b), series_scale_K_then_D=affine(tk, d),
                  CRK_then_sigma=affine(crk, sigma(t)),
                  CRK_then_D_at_1_2_3=affine(crk, *points[:, None, :]),
                  series_scale_K_then_D_at_1_2_3=affine(tk, *points[:, None, :]),
                  series_scale_K_then_sigma=affine(tk, sigma(t)))
    assert result['DK_then_short_r'] == [852, 216]
    assert result['CRK_then_B'] == [864, 204]
    assert result['series_scale_K_then_sigma'][1] == 0
    assert result['CRK_then_D_at_1_2_3'] == [864, 12, 12, 12]
    return result


def make_d(roots):
    d = zero(36, roots.shape[1])
    d[-1] = 1
    for i, a in enumerate(roots):
        d[34-i:35] ^= M(d[35-i:], a)
    return d


def eval_at(p, x):
    y = np.zeros_like(x)
    for z in p[::-1]:
        y = M(y, x) ^ z
    return y


def make_p(roots, amps):
    assert roots.shape == amps.shape and (amps != 0).all()
    p = zero(35, roots.shape[1])
    for i in range(len(roots)):
        p ^= M(amps[i], make_d(np.delete(roots, i, 0))[1:])
    return p


def derivative(d):
    y = zero(35, len(d[0]))
    y[::2] = d[1::2]
    return y


def selector_rank():
    """All positive rows for the same point, with independently variable payload."""
    seed = 0x251882
    rng = np.random.default_rng(seed)
    n = 1152
    roots = np.ones((35, n), Z)
    roots[1:] = np.stack([rng.choice(4094, size=34, replace=False)+2 for _ in range(n)]).T
    d0 = make_d(roots)
    assert not eval_at(d0, roots).any()
    assert eval_at(derivative(d0), roots).all()
    k = rng.integers(1 << 12, size=(35, n), dtype=Z)
    while True:
        bad = np.flatnonzero(~eval_at(k, roots).all(0))
        if not len(bad):
            break
        k[:, bad] = rng.integers(1 << 12, size=(35, len(bad)), dtype=Z)
    res = {}
    for name in ('monic', 'arbitrary_nonzero_scale'):
        d = d0 if name == 'monic' else M(d0, rng.integers(1, 4096, n, dtype=Z))
        p = j.rem(mono_mul(derivative(d), k), d)
        dd, kk, ll, t = forward(d, p)
        equal(dd, d)
        equal(kk, k)
        d2, p2, ll2, tt = backward(dd, kk)
        equal(d, d2)
        equal(p, p2)
        equal(ll, ll2)
        equal(t, tt)
        c, b = split_d(d)
        cc, r = swap(c, b)
        equal(cc, c)
        cols = np.vstack((c, r, k))
        ranks = {key: affine(value)[0] for key, value in {
            'DK': np.vstack((d, k)), 'CR': np.vstack((c, r)),
            'CRK': cols, 'CRL': np.vstack((c, r, ll)),
            'series_scale_K': np.vstack((t, k)), 'series_scale_L': np.vstack((t, ll))
        }.items()}
        fixed = 12 if name == 'monic' else 0
        assert ranks['DK'] == 852-12-fixed
        assert ranks['CRK'] == 864-fixed and ranks['CR'] == 444-fixed
        assert ranks['series_scale_K'] == 864
        res[name] = dict(ranks=ranks, SHA256_CRK=digest(cols), SHA256_DP=digest(np.vstack((d, p))))
    return dict(seed=seed, point=1, full_support_degree=35, positives_per_family=n,
                supports_SHA256=digest(roots), families=res,
                domain='Split degree 35 with all 35 errors nonzero. S3 port with monic or variable scale. No asserted relation between these scales and a particular upstream circuit.',
                scope='An affine test which vanishes for every positive must vanish on the ambient affine span. Only a direct zero test on the listed record, not general nonlinear selectors.')


def parse_stats(raw):
    n = (len(raw)-1)//2
    pos = zero(raw.shape[1])
    biggest = np.ones_like(pos)
    blocks = Counter()
    for k in range(n):
        ids = np.flatnonzero(pos == k)
        if not len(ids):
            continue
        for e, sel in groups(digit_order(raw[2*k:-1, ids])):
            h = 2*e+1
            take = ids[sel]
            pos[take] += h
            biggest[take] = np.maximum(biggest[take], h)
            blocks[h] += len(take)
    assert (pos == n).all()
    return biggest, blocks


def audit_readout(d, p, k, l, expect=None):
    """Check all roots via divisibility by the square-free, unpadded locator."""
    h = j.first(d)
    s = h//2
    proj = l.copy()
    proj[:34][np.arange(34)[:, None] < 2*s] = 0
    canonical = j.dw.apply(d, proj)
    if expect is not None:
        equal(canonical, expect)
    f = mono_mul(derivative(d), k)
    f[:35] ^= p
    for a, ids in groups(h):
        true = d[a:, ids]
        assert not j.rem(k[:, ids] ^ canonical[:, ids], true).any()
        assert not j.rem(f[:, ids], true).any()
    return canonical


def extra_split():
    # R12 support witnesses, R24 derivative witness and R13 independent jumps.
    base = LAB / 'free_width_arch_12' / 'receipts'
    old = [json.loads((base/(key+'.json')).read_text(encoding='utf-8-sig'))['VERIFIED']
           for key in ('exceptional', 'second_support')]
    r12 = [old[0]['directed']['chosen_place']]
    for rec in old:
        r12 += rec['support_holdout']['examples']
    assert len(r12) == 8
    r13 = json.loads((LAB/'free_width_arch_13'/'receipts'/'distribution.json').read_text(encoding='utf-8-sig'))['VERIFIED']['examples']
    assert len(r13) == 6
    items = [('R12', row['roots'], None) for row in r12]
    items.append(('R24_q_divides_B', list(range(1, 34))+[109, 2357], None))
    items += [('R13', row['roots'], row['amplitudes']) for row in r13]
    items += [('all_weights', list(range(1, k+1)), None) for k in range(36)]
    # For 35-2s odd roots, choose the last one to make sum(1/x)=0.
    # This forces b(0)=0, so unpadding alone would leave a common X.
    for s in range(1, 17):
        m = 35-2*s
        for start in range(1, 400):
            a = np.arange(start, start+m-1, dtype=Z)
            z = int(I[np.bitwise_xor.reduce(I[a])])
            if z and z not in a:
                items.append(('marked', a.tolist()+[z], None))
                break
        else:
            raise AssertionError('missing marked case')
    ds, ps, values = [], [], []
    for m, (tag, support, amps) in enumerate(items):
        assert len(set(support)) == len(support)
        v = np.asarray(support, Z)[:, None]
        assert (v > 0).all() and (v < 4096).all()
        w = np.arange(1, len(v)+1, dtype=Z)[:, None] if amps is None else np.asarray(amps, Z)[:, None]
        z = 1 if tag.startswith('R') else 17*m+1
        ds.append(M(make_d(v), z))
        ps.append(M(make_p(v, w), z))
        values.append((v, w))
    d, p = np.hstack(ds), np.hstack(ps)
    c, b = split_d(d)
    dd, k, l, t = forward(d, p)
    equal(dd, d)
    s, r, v, raw = audit(c, b, t)
    d2, p2, l2, t2 = backward(dd, k)
    equal(d, d2)
    equal(p, p2)
    equal(l, l2)
    equal(t, t2)
    audit_readout(d, p, k, l)
    assert not grid(b[:, 8:9])[:2].any() and digit_order(raw[:-1, 8:9])[0] > 0
    assert (s[-16:] == np.arange(1, 17)).all() and not b[s[-16:], np.arange(len(s)-16, len(s))].any()
    assert set(map(int, s)) == set(range(18))
    for ix, (v, w) in enumerate(values):
        equal(eval_at(k[:, ix:ix+1], v), w)
    big, events = parse_stats(raw)
    return dict(rows=len(items), sources=dict(Counter(i[0] for i in items)),
                original_R12_failing_m=[int(row['first_nonunit_m']) for row in r12],
                R24_B_zero_at_q_e=int(digit_order(raw[:-1, 8:9])[0]),
                s_hist=hist(s), max_h=hist(big), blocks=dict(events),
                directly_evaluated_incidents=sum(len(v[0]) for v in values),
                DP_SHA256=digest(np.vstack((d, p))), ratio_SHA256=digest(t), failures=0)


def artificial():
    # Construct every possible odd position/length at degree 18 by synthesis.
    rng = np.random.default_rng(0x25AB)
    tapes = []
    intended = Counter()
    for h in range(1, 19, 2):
        for k in range(19-h):
            v = rng.integers(1, 4096, (37, 2), dtype=Z)
            v[2*k:2*k+h-1] = 0
            # First column also checks interior/trailing zero payload digits.
            v[2*k+h+1:2*(k+h), 0] = 0
            tapes.append(v)
            intended[h] += 2
    a = np.hstack(tapes)
    c, g = build_reverse(reverse_blocks(a))
    # A rare drop of the declared leading coefficient is valid as long as
    # at least one of the two declared leading coefficients survives.
    assert c[18].all()
    raw = strip(c, g)
    equal(raw, a)
    c1, r = swap(c, g)
    c2, g2 = swap(c1, r)
    equal(c1, c)
    equal(c2, c)
    equal(g2, g)
    assert not j.rem(mono_mul(g, r) ^ qpow(17), c).any()
    t = ratio_cut(c, g)
    cc, gg = from_ratio(t)
    equal(c, cc)
    equal(g, gg)
    z = mono_mul(c, unpack(t[:-1]))
    z[:18] ^= r
    assert not grid(z)[:36].any()
    biggest, events = parse_stats(raw)
    assert hist(biggest) == {str(k): v for k, v in intended.items()}
    # Include R24's old degenerate Hankel pivots and R11 multiplicities.
    cs, bs = [], []
    for h in range(1, 19):
        for z in (2, 3):
            b = qpow(17)[:18, 0].copy()
            if h < 18:
                b[18-h:] ^= M(z, qpow(17)[:h, 0])
            if b[17]:
                break
        assert b[0] and b[17]
        bs.append(M(b, I[b[17]]))
        v = zero(19)
        v[18] = 1
        cs.append(v)
    for h in range(1, 9):
        for s in range(17-2*h):
            a = zero(18, 1)
            a[s:s+2*h+1] = qpow(h)
            b = zero(18, 1)
            b[-1] = 1
            cs.append(compose(a, b)[:, 0])
            bs.append(b[:, 0])
    c, b = np.stack(cs, axis=1), np.stack(bs, axis=1)
    assert len(cs) == 82
    # Exercise every coordinate of the admissible RHS and the zero vector.
    t = ratio_cut(c, lift(c, b))
    s, r, _, _ = audit(c, b, t)
    d = join_d(c, b)
    v = np.tile(np.hstack((np.eye(34, dtype=Z), zero(34, 1))), (1, len(cs)))
    v[(np.arange(34) % 17)[:, None] < np.repeat(s, 35)] = 0
    dd = np.repeat(d, 35, axis=1)
    tt = np.repeat(t, 35, axis=1)
    y = rotate_payload(dd, hankel(tt, v))
    equal(v, sjs(dd, y))
    cc, gg = from_ratio(t)
    equal(c, cc)
    equal(b, unlift(cc, gg))
    assert raw.shape[1] == sum(intended.values()) == 180
    return dict(non_split_only=True, tapes=raw.shape[1], max_h=hist(biggest),
                blocks=dict(events), all_odd_positions_1_to_17=True, SHA256=digest(raw),
                R24_formal_hankel=18, R11_formal_multiplicities=64,
                basis_and_zero_columns=v.shape[1], failures=0)



def collision():
    # Keep C, K, s, D* leading coefficient and even the terminal scalar
    # identical. Use all split cubics in one line of the S3 parameter set.
    xs = np.arange(1, 4096, dtype=Z)
    for a0 in range(1, 80):
        a1 = 7
        c0 = np.asarray([a0, a1, 1], Z)[:, None]
        g = xs ^ M(eval_at(c0, xs), I[root[sq(xs) ^ xs ^ DELTA]])
        viable = np.flatnonzero(np.bincount(g, minlength=4096) == 3)
        if len(viable) < 30:
            continue
        c = zero(19, len(viable))
        c[16:] = c0
        b = zero(18, len(viable))
        b[16] = viable
        b[17] = 1
        t = strip(c, lift(c, b))
        count = np.bincount(t[-1], minlength=4096)
        both = np.flatnonzero(count >= 2)
        if not len(both):
            continue
        ix = np.flatnonzero(t[-1] == both[0])[:2]
        c = c[:, ix]
        b = b[:, ix]
        d = join_d(c, b)
        roots = np.stack([xs[g == z] for z in viable[ix]], axis=1)
        equal(make_d(roots), d)
        p = make_p(roots, np.ones_like(roots))
        dd, k, l, ratio = forward(d, p)
        equal(dd, d)
        equal(k[:, 0], k[:, 1])
        assert (k[0] == 1).all() and not k[1:].any()
        equal(c[:, 0], c[:, 1])
        assert ratio[-1, 0] == ratio[-1, 1] and b[16, 0] != b[16, 1]
        assert not np.intersect1d(roots[:, 0], roots[:, 1]).size
        d2, p2, _, _ = backward(dd, k)
        equal(d, d2)
        equal(p, p2)
        return dict(s=16, reduced_c=[a0, a1, 1], K=[1], lambda_terminal=int(both[0]),
                    b_constants=viable[ix].tolist(), disjoint_supports=roots.T.tolist(),
                    amplitudes='all one in the K convention', admissible_split_choices=len(viable),
                    scope='C, K, s and the terminal scalar alone do not identify b. Monic S3 examples.')
    raise AssertionError('no split collision')


def collect():
    rows, p = j.dw.data()
    data = j.data6()
    assert not rows.flags.writeable and not p.flags.writeable and not data.flags.writeable
    r24 = json.loads((LAB/'free_width_arch_24'/'max_twisted'/'receipt.json').read_text(encoding='utf-8-sig'))['VERIFIED']['cohorts']
    main, rank, offset = {}, None, 0
    for name, count in (('historical', 14), ('directed', 664), ('weighted', 102400)):
        sha = {key:hashlib.sha256() for key in ('DP','DK','unprojected_DK','restored','moments','short_r','R','tape','ratio')}
        nums, hist_s, hist_h, blocks = Counter(), Counter(), Counter(), Counter()
        for start in range(0, count, 4096):
            n = min(count-start, 4096)
            span = slice(start+offset, start+offset+n)
            d = rows[span, :36].T.astype(Z)
            pp = p[span].T.astype(Z)
            # Only these two records are supplied. The inverse receives
            # exactly the computed, unprojected scan pair.
            dd, k, l, t = forward(d, pp)
            d2, p2, l2, t2 = backward(dd, k)
            equal(d, dd)
            equal(d, d2)
            equal(pp, p2)
            equal(l, l2)
            equal(t, t2)
            c, b = split_d(d)
            s, r, short, raw = audit(c, b, t)
            equal(s, j.first(d)//2)
            expected = rows[span, 71:].T.astype(Z)
            canonical = audit_readout(dd, pp, k, l, expected)
            src = data[j.COHORTS[name]][start:start+n, :70].T.astype(Z)
            equal(j.series(d2[::-1], src, 70), np.vstack((p2[::-1], zero(35, n))))
            big, events = parse_stats(raw)
            blocks.update(events)
            hist_s.update(hist(s))
            hist_h.update(hist(big))
            nums.update(rows=n, support_incidents=int((35-j.first(d)).sum()),
                        with_padding=int((s > 0).sum()),
                        marker_used=int(((s > 0) & (b[s, np.arange(n)] == 0)).sum()),
                        block_jumps=int((big > 1).sum()),
                        lambda_not_one=int((t[-1] != 1).sum()),
                        extended_R_differs=int((r != short).any(0).sum()),
                        changed_K_representative=int((k != canonical).any(0).sum()),
                        R_leading_zero=int((r[-1] == 0).sum()),
                        C_extra_X=int((j.first(c) > s).sum()))
            for key, arr in zip(sha, (np.vstack((d, pp)), np.vstack((d, canonical)),
                                     np.vstack((d, k)), np.vstack((d2, p2)), src,
                                     short, r, raw, t), strict=True):
                sha[key].update(j.canonical_bytes(arr))
            if name == 'weighted' and start+n == count:
                rank = cut(d[:, -2048:], canonical[:, -2048:], r[:, -2048:], short[:, -2048:], t[:, -2048:])
            if name == 'weighted' and (start+n) % 20480 == 0:
                print('weighted completed', start+n, flush=True)
        dig = {key:v.hexdigest() for key, v in sha.items()}
        ref = r24[name]['SHA256']
        assert dig['DP'] == dig['restored'] == ref['DP']
        assert dig['moments'] == ref['moments']
        assert dig['DK'] == ref['DK']
        assert dig['short_r'] == ref['r']
        assert nums['rows'] == count
        main[name] = dict(counts=dict(nums), s=dict(hist_s), maximum_block=dict(hist_h),
                          blocks=dict(blocks), SHA256=dig, failed_congruences=0,
                          failed_return=0, failed_readout=0, failed_word_clears=0)
        print('VERIFIED', name, dict(nums), flush=True)
        offset += count
    assert offset == 103078
    return main, rank


def compositions(n):
    if not n:
        yield ()
    for h in range(1, n+1, 2):
        for tail in compositions(n-h):
            yield (h,)+tail


def price(k):
    return 42*k['M'] + 99*k['E'] + 102*k['I']


def steps(blocks):
    # Bilinear product proxy. Dividing a pair by a known unit charges
    # one E after an inverse costing 3M+I (or two M after I for a scalar).
    # If the two low coordinates of d*f are known, m points determine
    # its q quotient of length m. Synthesis pays for all m+2 coordinates.
    descend, scale, up, restore, ratio = (Counter() for _ in range(5))
    scale['I'] = 1
    n = sum(blocks)
    done = 0
    for h in blocks:
        e = h//2
        k = e + 1
        m = n-done-h
        descend.update(M=(m*k+3 if m else 2*k), E=k if m else 0, I=1)
        scale.update(M=2*k)
        up.update(M=k*(done+2))
        restore.update(M=k*(m+2))
        size = done+e+1
        # The unchanged scaling is held in the now inverted lead.
        terms = sum((i-1)//p for p in (2, 4, 16) for i in range(1, size))
        ratio.update(M=3, E=2*(size-1)+terms, I=1)
        done += h
    return dict(strip=descend, scale=scale, reverse_product=up, original_product=restore,
                series_inversions=ratio, J=descend+scale+up,
                series_forward=descend+scale+ratio, series_restore=ratio+scale+restore)


def ledger():
    simple = steps((1,)*18)
    all_costs = [steps(v) for v in compositions(18)]
    mn = {name:min(price(v[name]) for v in all_costs) for name in simple}
    mx = {name:max(price(v[name]) for v in all_costs) for name in simple}
    detail = {name:dict(M=u['M'], E=u['E'], I=u['I'], proxy_T=price(u)) for name, u in simple.items()}
    for key in ('J', 'series_forward', 'series_restore'):
        assert mx[key] == detail[key]['proxy_T']
    # Audit finite interpolation assumptions. Distinct nodes have nonzero q.
    xx = np.arange(4096, dtype=Z)
    assert (sq(xx) ^ xx ^ DELTA).all()
    # Full matrix basis check for every tail size against monomials.
    for m in range(18):
        f = np.tile(np.eye(m+1, dtype=Z), (1, 2))
        a = np.repeat(np.eye(2, dtype=Z), m+1, axis=1)
        v = grid(mono_mul(f, a))
        out = zero(m, len(a[0]))
        tail_add(out, grid(f), a)
        equal(out, v[2:])
        equal(kmul(pair0(grid(f)), a), v[:2])
    transport = 2*(2*33+4*34)
    form = 3*42+102+42*99+51*42
    four = 4*mx['J'] + 42*transport
    via_series = 2*(mx['series_forward']+mx['series_restore']) + 42*transport
    return dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
        exact_Q=None, exact_T=None, full_Q=None, full_T=None, S3_HMR=None,
        target_achieved=False, comparison_target_T=105000, comparison_target_Q=889,
        prices=dict(M=42, E=99, I=102), simple_blocks=detail,
        odd_compositions=len(all_costs), min_path_proxy_T=mn, max_path_proxy_T=mx,
        payload_proxy_M=transport, payload_proxy_T=42*transport,
        four_J_plus_payload_without_access_T=four, R24_gamma_and_sigma_without_center_T=form,
        four_J_two_expansions_payload_T=four+2*form,
        four_J_four_expansions_payload_T=four+4*form,
        full_word_route_series_cut_plus_payload_T=via_series,
        strict_scope='Arithmetic comparison only. Max path is not a coherent worst-case circuit. R24 expansion uses extra storage, charged twice optimistically or four times with explicit arithmetic reversal.',
        widths_data_only=dict(DP_bits=852, literal_with_live_s_worst_bits=869, CR_one_bank_bits=864,
                              series_scale_one_bank_bits=864, series_scale_two_banks_bits=1272,
                              free_at_889_before_any_temporaries=25),
        excluded=['coherent tests for q order and X padding, marker, permutations, and routing',
                  'variable overwrites, reciprocal temporaries, uncomputation, phase and HMR',
                  '34 separate destination words in the demonstrated XOR transport do not fit 889 Q',
                  'triangular frames, readout, upstream moment conversion and integration'],
        provenance='M,E,I are word costs from R24/max_twisted, R12/PLACE. Tail interpolation from R16/right. H and SJS^T prices use R24. No physical synthesis or gate claim.')


def main():
    model = ledger()
    print('MODEL', model['simple_blocks'], flush=True)
    split = extra_split()
    formal = artificial()
    same = collision()
    witness = selector_rank()
    print('DIRECTED', split, formal, same, flush=True)
    print('RANK', witness, flush=True)
    cohorts, affine_cut = collect()
    verified = dict(license='Apache-2.0', benchmark='Fixed Google VQCC DQI public bounded distance only',
        scope='Reversible word operations. No gate simulation, no phase claim, no competition score.',
        supplied='Only D*, P* in the forward pass and its actual D*, K in the backward pass. Reference K, moments and R24 digests are check-only.',
        q=Q, kappa=KAPPA, rows=103078, cohorts=cohorts, split=split, formal=formal,
        same_C_K_collision=same, affine_cut=affine_cut, affine_selector=witness,
        transport='37-word record and two separate 34-word payload banks plus the top word. Both bank clears checked.',
        mapping='J keeps C and replaces G by q^17/G mod C. Its 37-word series cut keeps the terminal scale and R/C mod q^18.',
        arithmetic_checks='All degrees 0..17 for q quotient monomial bases, 4096 checks of q(x) != 0.')
    hand = dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
                exact_T=None, exact_Q=None, target_achieved=False, scope=verified['scope'],
                supplied=verified['supplied'], mapping=verified['mapping'], transport=verified['transport'],
                rows=103078, weighted=cohorts['weighted'], split=split, formal=formal,
                affine_cut=affine_cut, affine_selector=witness, same_C_K_collision=same,
                projected=model, runner=r'python -I -B ..\guard.py check.py')
    for file, obj in [('receipt.json', dict(VERIFIED=verified, PROJECTED=model)), ('handoff.json', hand)]:
        Path(file).write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+'\n', encoding='utf-8')
    print('VERIFIED word round trips and receipts', affine_cut, flush=True)


if __name__ == '__main__':
    main()

