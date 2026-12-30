# SPDX-License-Identifier: Apache-2.0
r"""A four-place direct Hankel pencil and a cofactor-free local defect transport.

Fixed DQI public bounded distance data only. Run via python -I -B ..\guard.py check.py.
Degrees of q-basis polynomials are declared grades, possibly with zero at the top.
All matrices, groups and traces in this program are classical word simulations.
"""
from collections import Counter
from functools import cache
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / 'free_width_arch_11' / 'chair'))
import fold as j

N, K, Z = 35, 2048, np.int32
mul, inv = j.mul, j.I
kr = mul(K, np.arange(4096, dtype=Z))
squares = j.sq(np.arange(4096, dtype=Z))


def equal(a, b):
    assert a.shape == b.shape and np.array_equal(a, b), (
        a.shape, b.shape, np.argwhere(a != b)[:4])


def zeros(n, w):
    return np.zeros((n, w), Z)


def unit(w):
    return np.ones((1, w), Z)


def first(mask):
    return np.where(mask.any(axis=0), mask.argmax(axis=0), len(mask))


def groups(x):
    for k in np.unique(x):
        yield int(k), np.flatnonzero(x == k)


def lin(m, a):
    out = zeros(len(m), a.shape[-1])
    for r, row in enumerate(m):
        idx = np.flatnonzero(row)
        if len(idx):
            out[r] = np.bitwise_xor.reduce(mul(a[idx], row[idx, None]), axis=0)
    return out


def matinv(m):
    n = len(m)
    y = np.hstack((m, np.eye(n, dtype=Z)))
    for k in range(n):
        p = k + int(np.flatnonzero(y[k:, k])[0])
        y[[p, k]] = y[[k, p]]
        y[k] = mul(y[k], inv[y[k, k]])
        col = y[:, k:k+1].copy()
        col[k] = 0
        y ^= mul(col, y[k])
    equal(y[:, :n], np.eye(n, dtype=Z))
    return y[:, n:]


# q^k, X*q^k basis. theta^2 = theta + K. The hat of a basis word
# is t^k (1+t)^(m-2k), times theta + t/(1+t) for the odd word.
@cache
def monomial_matrix(n):
    v = zeros(n, n)
    if n:
        v[0, 0] = 1
    for i in range(1, n):
        if i & 1:
            v[1:, i] = v[:-1, i-1]
        else:
            v[:, i] = kr[v[:, i-2]]
            v[1:, i] ^= v[:-1, i-2]
            v[2:, i] ^= v[:-2, i-2]
    return v


@cache
def q_matrix(n):
    return matinv(monomial_matrix(n))


def mono(x):
    return lin(monomial_matrix(len(x)), x)


def qb(x):
    return lin(q_matrix(len(x)), x)


@cache
def chart(m):
    out = zeros(2*m+2, m+1)
    for k in range(m+1):
        a, b = divmod(k, 2)
        s = m - 2*a
        for t in range(s+1):
            if (t & s) == t:
                out[2*(a+t)+b, k] = 1
            if b and t and ((t-1) & (s-1)) == t-1:
                out[2*(a+t), k] = 1
    return out


@cache
def binary_rows(m):
    return [np.flatnonzero(r) for r in chart(m)]


def hat(x, length=None):
    n = len(x) if length is None else min(length, len(x))
    w = x.shape[1]
    y = zeros(2*n, w)
    for k, jj in enumerate(binary_rows(len(x)-1)[:2*n]):
        if len(jj):
            y[k] = np.bitwise_xor.reduce(x[jj], axis=0)
    return y.reshape(n, 2, w)


@cache
def from_half(h):
    assert h & 1
    return matinv(chart(h)[:h+1])


@cache
def twist(h):
    # Given the 2h negative Laurent coefficients of f, return [q^h f]_+.
    p = monomial_matrix(2*h+1)[:, -1]
    u = zeros(2*h, 2*h)
    for k in range(2*h):
        u[:2*h-k, k] = p[k+1:]
    return u


@cache
def jet_matrix(h):
    # (1+t)^(-2h) * hat(H), H=[q^h f]_+, grade of H is 2h-1.
    z = lin(chart(2*h-1)[:2*h], lin(q_matrix(2*h), twist(h)))
    z = z.reshape(h, 2, 2*h)
    for _ in range(2*h):
        z = np.bitwise_xor.accumulate(z, axis=0)
    return z.reshape(2*h, 2*h)


@cache
def moment_matrix(h):
    return matinv(jet_matrix(h))


def ext(x, y):
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    ac = mul(a, c)
    return np.stack((ac ^ kr[mul(b, d)], ac ^ mul(a ^ b, c ^ d)), axis=-2)


def esq(x):
    b = squares[x[..., 1, :]]
    return np.stack((squares[x[..., 0, :]] ^ kr[b], b), axis=-2)


def recip(x):
    a, b = x
    t = squares[a] ^ mul(a, b) ^ kr[squares[b]]
    assert t.all()
    return mul(np.stack((a ^ b, b)), inv[t])


def series(num, den, n):
    # Word reference by long division, with one inverse. Only a requested
    # window survives a call. No coefficient from this scratch enters a peel.
    w = den.shape[-1]
    a = np.zeros((n, 2, w), Z)
    m = min(len(num), n)
    a[:m] = num[:m]
    scale = recip(den[0])
    for k in range(n):
        a[k] = ext(a[k], scale)
        ell = min(n-k, len(den))
        if ell > 1:
            a[k+1:k+ell] ^= ext(den[1:ell], a[k])
    return a


def window(d, a, lo, hi, fast=False):
    w = d.shape[1]
    if not len(a):
        return zeros(2*(hi-lo), w).reshape(hi-lo, 2, w)
    divide = middle_series if fast else series
    return divide(hat(a), hat(d), hi)[lo:].copy()


def pmul(x, y):
    # Monomial product, increasing powers of X.
    if len(y) > len(x):
        return pmul(y, x)
    out = zeros(len(x)+len(y)-1, max(x.shape[1], y.shape[1]))
    for k, row in enumerate(y):
        out[k:k+len(x)] ^= mul(x, row)
    return out


def times_digit(y, d):
    # (a+bX) times a q-basis polynomial.
    if len(d) != 2:
        return qb(pmul(mono(y), mono(d)))
    a, b = d
    z = zeros(len(y)+1, y.shape[1])
    u, v = y[::2], y[1::2]
    au = mul(u, a)
    bv = mul(v, b)
    z[:len(y):2] = au
    z[1::2] = au
    z[:2*len(v):2] ^= kr[bv]
    z[2::2] ^= bv
    z[1:2*len(v):2] ^= mul(u[:len(v)] ^ v, a ^ b)
    if len(u) > len(v):
        z[-1] = mul(u[-1], b)
    return z


def canonical(d, a):
    c = d[-1].copy()
    if len(a):
        c[c == 0] = a[-1, c == 0]
    assert c.all()
    return mul(np.vstack((d, a)), inv[c])


def pair(board, n):
    return board[:n+1], board[n+1:2*n+1]


def tail(board, n):
    return board[2*n+1:].reshape(N-n, 2, board.shape[1])

# F/E ledger for the explicit arithmetic program. Public linear maps, index
# controls, conditional moves and reversible cleanup are outside this model.
class Book:
    def __init__(self, fast=False):
        self.fast = fast
        self.clocks = {}
        self.last = Counter()
        self.parts = {}
        self.events = Counter()

    def charge(self, name, w, F=0, E=0, IF=0, IE=0):
        c = self.parts.setdefault(name, Counter())
        for key, x in zip(('F', 'E', 'IF', 'IE'), (F, E, IF, IE)):
            c[key] += int(w)*int(x)

    def division(self, name, w, n, size):
        t = min(n, size)
        cost = n*t-t*(t-1)//2
        if self.fast and name in ('prediction', 'restore_consumed', 'restore_padding'):
            cost = tri(n)
        self.charge(name, w, E=cost, IE=1)

    def cut(self, n):
        if self.fast:
            now = sum(self.parts.values(), Counter())
            self.clocks[str(n)] = price(now-self.last)
            self.last = now

    def values(self):
        return dict(by_start=self.clocks, parts={k: price(v) for k, v in self.parts.items()},
                    arithmetic=price(sum(self.parts.values(), Counter())),
                    events=dict(self.events))


def price(c):
    return dict(F=int(c['F']), E=int(c['E']), IF=int(c['IF']), IE=int(c['IE']),
                T=int(42*c['F']+99*c['E']+102*c['IF']+228*c['IE']))


@cache
def vand(n):
    v = np.ones((n, n), Z)
    for k in range(1, n):
        v[:, k] = mul(v[:, k-1], np.arange(n, dtype=Z))
    return v, matinv(v)


def vmul(a, b):
    # Exactly len(a)+len(b)-1 variable F products.
    v, vi = vand(len(a)+len(b)-1)
    return lin(vi, mul(lin(v[:, :len(a)], a), lin(v[:, :len(b)], b)))


def psq(x):
    y = zeros(2*len(x)-1, x.shape[-1])
    y[::2] = squares[x]
    return y


def pencil(m):
    """det(H1+X H0). All entries of the pencil are affine in X.

    Char 2 pairs permutations with their inverses. For h=4 the entire
    answer is the sum of three products over perfect matchings.
    There is no lower-order numerator, intermediate fraction or pivot.
    """
    h = len(m)//2

    def b(i, k):
        return m[i+k:i+k+2][::-1]

    def c(i, k):
        return vmul(b(i, i), b(k, k)) ^ psq(b(i, k))

    if h == 4:
        return (vmul(c(0, 1), c(2, 3)) ^ vmul(c(0, 2), c(1, 3))
                ^ vmul(c(0, 3), c(1, 2)))
    if h == 3:
        return (vmul(b(0, 0), c(1, 2)) ^ vmul(b(1, 1), psq(b(0, 2)))
                ^ vmul(b(2, 2), psq(b(0, 1))))
    if h == 2:
        return c(0, 1)
    assert h == 1
    return b(0, 0)


@cache
def numerator_maps(h):
    # m is the expansion of H/q^h. Continue linearly, apply the transpose
    # of multiplication of a degree h and a degree h-1 polynomial, then
    # take the polynomial part of q^h times the resulting high window.
    v, vi = vand(2*h)
    z = np.vstack((np.eye(2*h, dtype=Z), zeros(h, 2*h)))
    qh = monomial_matrix(2*h+1)[:-1, -1]
    for k in range(h):
        z[2*h+k] = lin(qh[None], z[k:k+2*h])[0]
    return v[:, :h+1], lin(vi.T, z[h:]), lin(twist(h)[:h, h:], v[:, :h].T)


def numerator(u, m):
    h = len(u)-1
    p, q, r = numerator_maps(h)
    return lin(r, mul(lin(p, u), lin(q, m)))


def choose(f, lower, book):
    """Largest reachable normal grade. Only a successful pencil gets V."""
    w = f.shape[-1]
    left = np.arange(w)
    r = len(f)
    for h in range(r, lower-1, -1):
        m = lin(moment_matrix(h), f[:h, :, left].reshape(2*h, -1))
        u = pencil(m)
        qu = qb(u)
        ok = qu[:2].any(axis=0)
        book.charge('pencil', len(left), F=(0, 0, 3, 15, 33)[h])
        book.events['singular_pencils'] += int((~ok).sum())
        if ok.any():
            sub = left[ok]
            v = qb(numerator(u[:, ok], m[:, ok]))
            book.charge('numerator', len(sub), F=2*h)
            yield sub, h, qu[:, ok], v
        left = left[~ok]
        if not len(left):
            return
    raise AssertionError('first odd block must be normal')


def ordq(a):
    w = a.shape[-1]
    if not len(a):
        return np.zeros(w, Z)
    m = (a[0] | a[1]) if len(a) > 1 else a[0]
    if m.all():
        return np.zeros(w, Z)
    return first(a != 0)//2


def clusters(x):
    if (x == x[0]).all():
        yield int(x[0]), slice(None)
    else:
        yield from groups(x)


def one_over(x):
    one = np.zeros((1, 2, x.shape[-1]), Z)
    one[0, 0] = 1
    return series(one, x, len(x))


def short_product(x, y, n):
    z = np.zeros((n, 2, x.shape[-1]), Z)
    for k in range(min(n, len(y))):
        b = min(n-k, len(x))
        z[k:k+b] ^= ext(x[:b], y[k])
    return z


def peel(d, a, r, back, book, z=None):
    """Only one shrinking column. A freed 2h-word slot holds 2e zero
    words and the h+1 coefficients of d_j. Read back starting at low k.
    back=False: all the way to c, transport the short defect.
    back=True: stop before crossing the preceding grid line from the left.
    """
    n, w = len(a), d.shape[-1]
    # If z is present it replaces the consumed r slots of the input. The
    # aggregate Delta is built ONLY for the isolated nonlocality witness.
    correction = np.zeros((0 if back else r, 2, w), Z) if z is None else z.copy()
    pending = [(np.arange(w), d, a, zeros(2*n, w), correction)]
    while pending:
        loc, p, y, tape, delta = pending.pop()
        while True:
            k = len(y)
            if not k or (back and k <= r):
                yield loc, k, tape, delta, p[0] if not k else None
                break
            es = ordq(y)
            if not (es == es[0]).all():
                for _, ix in groups(es):
                    pending.append((loc[ix], p[:, ix], y[:, ix], tape[:, ix], delta[:, :, ix]))
                break
            e = int(es[0])
            h = 2*e+1
            assert h <= k
            if back and h == k:
                yield loc, k, tape, delta, None
                break
            s = k-h
            b = y[2*e:]
            assert len(b) == s+1 and b[:2].any(axis=0).all()
            if e:
                # The grade drop in p/b is h, equal to the grade of d_j.
                x = series(hat(p, e+1), hat(b, e+1), e+1)
                digit = lin(from_half(h), x.reshape(h+1, -1))
            else:
                bb = b[:2] if len(b) > 1 else np.vstack((b, zeros(1, len(loc))))
                digit = ext(p[:2], recip(bb))
            book.division('strip_divide', len(loc), e+1, len(b))
            tape[2*s+2*e:2*k] = digit
            v = p ^ times_digit(b, digit)
            assert not v[:2*e+2].any()
            # A single all-coefficient product by a degree-h polynomial.
            book.charge('strip_product', len(loc), F=k+1)
            book.events['stripped'] += len(loc)
            if not back and k-e < r:
                length = r-(k-e)
                x = hat(p, length)
                t = hat(b, length)
                g = short_product(x, t, length)
                if z is None:
                    delta[k-e:] ^= one_over(g)
                else:
                    # Write z/(1+t^s z/(p b)) = z + t^s z^2/(p b+t^s z).
                    # 'delta' holds z itself in this branch, no G,B or Delta.
                    shift = k-e
                    if shift < length:
                        g[shift:] ^= delta[:length-shift]
                    num = np.zeros_like(g)
                    num[::2] = esq(delta[:(length+1)//2])
                    delta[shift:] ^= series(num, g, length)
                book.charge('defect_transport', len(loc),
                            E=sum(min(len(x), length-z) for z in range(len(t))))
                book.division('defect_transport', len(loc), length, length)
                book.events['reciprocal_terms'] += len(loc)
            p, y = b, v[2*e+2:]


def lift(tape, k, u, v, book):
    """Lift only the requested first column through the peeled prefix.
    Entries in the scratch suffix are local columns, never D_{i+1..i+h-1}.
    """
    n, w = len(tape)//2, u.shape[1]
    result = zeros(2*(n-k+len(v))+1, w)
    todo = [(np.arange(w), tape, k, u, v)]
    while todo:
        loc, t, s, p, a = todo.pop()
        while s < n:
            es = ordq(t[2*s:])
            if not (es == es[0]).all():
                for _, ix in groups(es):
                    todo.append((loc[ix], t[:, ix], s, p[:, ix], a[:, ix]))
                break
            e = int(es[0])
            h = 2*e+1
            assert s+h <= n
            digit = t[2*s+2*e:2*(s+h)]
            if not len(a):
                assert (p == 1).all()
                d = digit
            else:
                d = times_digit(p, digit)
                d[2*e+2:] ^= a
                book.charge('lift_product', len(loc), F=len(d))
            if e:
                p = np.vstack((zeros(2*e, len(loc)), p))
            p, a = d, p
            s += h
            book.events['lifted'] += len(loc)
        else:
            result[:, loc] = canonical(p, a)
            book.charge('normalization', len(loc), F=2*len(a)+1, IF=1)
    return result

def diff(d, a, raw, hi, book):
    n = len(a)
    if n:
        book.division('prediction', d.shape[1], hi, n+1)
    return raw[:hi-n] ^ window(d, a, n, hi, book.fast)


def first_diff(d, a, raw, r, book):
    n = len(a)
    w = d.shape[1]
    y = diff(d, a, raw, n+r, book)
    e = first(y.any(axis=1))
    # If the grid ends before the first discrepancy, only those lanes
    # need a longer stop/jump test. This is data control in the word model.
    if r < len(raw):
        ix = np.flatnonzero(e == r)
        if len(ix):
            extra = diff(d[:, ix], a[:, ix], raw[:, :, ix], N, book)
            e[ix] = first(extra.any(axis=1))
    return y, e


def zseries(d, x, book):
    # z = Dhat^2 (S - Ahat/Dhat)/t^i. Frobenius kills all odd powers.
    if len(d) == 1:
        assert (d == 1).all()
        return x
    n = len(x)
    out = np.zeros_like(x)
    f = esq(hat(d, (n+1)//2))
    for k in range(len(f)):
        out[2*k:] ^= ext(x[:n-2*k], f[k])
    book.charge('defect_square', d.shape[1], E=sum(n-2*k for k in range(len(f))))
    return out


def transport(z, delta, c, book):
    r, _, w = z.shape
    assert c.all() and not delta[0].any()
    # d = 1+z*Delta, d[0]=1. Divide in place from low to high.
    u = z.copy()
    d = short_product(z, delta[1:], r-1)
    for k in range(r-1):
        u[k+1:] ^= ext(d[:r-1-k], u[k])
    book.charge('local_series', w, E=r*(r-1), F=2*r, IF=1)
    return mul(u, inv[squares[c]])


def next_columns(d, a, raw, r, y, e, book):
    """Called on lanes with the same first discrepancy e."""
    n = len(a)
    w = d.shape[-1]
    first_h = 2*e+1
    if n+first_h > N:
        raise ValueError('late defect')
    if first_h > r:
        # The first jump crosses this cut. Delta*z^2 begins at first_h.
        x = diff(d, a, raw, n+first_h, book)[e:]
        z = zseries(d, x, book)
        for loc, k, t, _, c in peel(d, a, 0, False, book):
            assert k == 0
            den = z[:, :, loc]
            top = np.zeros((1, 2, len(loc)), Z)
            top[0, 0] = squares[c]
            u = lin(from_half(first_h), series(top, den, e+1).reshape(first_h+1, -1))
            v = zeros(first_h, len(loc))
            v[-1] = 1
            book.division('crossing_jump', len(loc), e+1, e+1)
            book.events['cross_'+str(first_h)] += len(loc)
            yield loc, first_h, lift(t, 0, u, v, book)
        return
    z = zseries(d, y, book)
    for loc, k, t, f, c in peel(d, a, r, False, book, z):
        assert k == 0 and c.all()
        if n:
            f = mul(f, inv[squares[c]])
            book.charge('local_scale', len(loc), F=2*r, IF=1)
        for ix, h, u, v in choose(f, first_h, book):
            book.events['pencil_'+str(h)] += len(ix)
            yield loc[ix], h, lift(t[:, ix], 0, u, v, book)


def capture(trace, i, loc, b):
    # Diagnostic bytes and hashes only. Never used to take a branch or invert it.
    assert i not in trace and len(b) == 71
    x = np.ascontiguousarray(b.T, dtype='<u2')
    wire = loc.astype('<u4').tobytes()+x.tobytes()
    trace[i] = (len(loc), hashlib.sha256(wire).hexdigest(), wire)


def forward(raw, book, trace):
    w = raw.shape[1]
    state = np.vstack((unit(w), lin(jet_matrix(N), raw)))
    idx = np.zeros(w, Z)
    out = zeros(71, w)
    for i in range(N+1):
        loc = np.flatnonzero(idx == i)
        if not len(loc):
            continue
        b = state[:, loc]
        capture(trace, i, loc, b)
        d, a = pair(b, i)
        s = tail(b, i)
        assert d[:2].any(axis=0).all()
        assert (d[-1] | (a[-1] if i else 0)).all()
        book.events['deficient_top_D'] += int((d[-1] == 0).sum())
        r = min(4-(i % 4), N-i)
        if r:
            x, orders = first_diff(d, a, s, r, book)
        else:
            orders = np.zeros(len(loc), Z)
        for e, take in groups(orders):
            ix = loc[take]
            if e == N-i:
                dm = mono(d[:, take])
                am = mono(a[:, take])
                if not dm[0].all() or not dm[-1].all():
                    raise ValueError('locator at zero or infinity')
                assert (dm[-1] == 1).all()
                out[N-i:N+1, ix] = dm
                out[2*N+1-i:, ix] = am
                idx[ix] = -1
                book.events['stops'] += len(ix)
                book.events['pad_positions'] += (N-i)*len(ix)
                book.events['degrees'] += i*len(ix)
                continue
            for sub, h, y in next_columns(d[:, take], a[:, take], s[:, :, take],
                                           r, x[:, :, take], e, book):
                dest = ix[sub]
                state[:2*(i+h)+1, dest] = y
                idx[dest] = i+h
                book.events['visits'] += len(dest)
                book.events['edge_%02d_%02d' % (i, i+h)] += len(dest)
        book.cut(i)
    assert (idx == -1).all() and (out[N] == 1).all()
    return out


def reverse(pair_out, book, trace):
    """The terminal D*,A* alone are the input. No pivots or tape persist."""
    w = pair_out.shape[1]
    pad = first(pair_out[:N+1] != 0)
    assert (pad <= N).all()
    state = zeros(71, w)
    idx = N-pad
    for z, loc in groups(pad):
        n = N-z
        assert not pair_out[N+1:N+1+z, loc].any()
        d = qb(pair_out[z:N+1, loc])
        a = qb(pair_out[N+1+z:, loc])
        state[:2*n+1, loc] = np.vstack((d, a))
        if z:
            state[2*n+1:, loc] = window(d, a, n, N, book.fast).reshape(2*z, -1)
            if n:
                book.division('restore_padding', len(loc), N, n+1)
        book.events['pad_positions'] += z*len(loc)
    for n in range(N, 0, -1):
        loc = np.flatnonzero(idx == n)
        if not len(loc):
            continue
        b = state[:, loc]
        capture(trace, n, loc, b)
        d, a = pair(b, n)
        r = n - ((n-1)//4)*4
        for sub, k, t, _, _ in peel(d, a, r, True, book):
            i = n-k
            assert 0 <= i < n
            dest = loc[sub]
            old = lift(t, k, unit(len(sub)), zeros(0, len(sub)), book)
            restored = window(d[:, sub], a[:, sub], i, n, book.fast)
            book.division('restore_consumed', len(sub), n, n+1)
            state[:2*n+1, dest] = np.vstack((old, restored.reshape(2*k, -1)))
            idx[dest] = i
            book.events['visits'] += len(sub)
            book.events['edge_%02d_%02d' % (i, n)] += len(sub)
        book.cut(n)
    assert not idx.any() and (state[0] == 1).all()
    capture(trace, 0, np.arange(w), state)
    return lin(moment_matrix(N), state[1:])


def validate(raw, out, dd, pp):
    d, a = pair(out, N)
    assert dd[-1].all()
    sc = inv[dd[-1]]
    equal(d, mul(dd, sc))
    q35 = monomial_matrix(71)[:, -1:]
    lifted = pmul(mul(pp, sc), q35)
    target = lifted ^ pmul(d, lin(twist(N), raw))
    assert not target[N:].any()
    equal(a, target[:N])


def synthetic():
    # Simple nonzero support. The prescribed endpoint orders follow from
    # taking inverse powers of q divided by the derivative of the locator.
    cases = [(m, e, side) for m in range(1, N+1) for e in range((m+1)//2)
             for side in ('front', 'back')]
    all_raw = zeros(2*N, len(cases))
    all_d = zeros(N+1, len(cases))
    all_p = zeros(N, len(cases))
    for m, loc in groups(np.array([x[0] for x in cases], Z)):
        alpha = np.arange(1, m+1, dtype=Z)
        exponent = np.array([N-cases[z][1] if cases[z][2] == 'front'
                             else N+1-m+cases[z][1] for z in loc], Z)
        der = np.ones(m, Z)
        locator = unit(1)
        for x in alpha:
            der = mul(der, np.where(x == alpha, 1, x ^ alpha))
            locator = pmul(locator, np.array([[x], [1]], Z))
        powers = np.ones((N+1, m), Z)
        for t in range(N):
            powers[t+1] = mul(powers[t], squares[alpha] ^ alpha ^ K)
        y = inv[mul(der, powers[exponent])]
        raw = zeros(2*N, len(loc))
        for t in range(2*N):
            raw[t] = np.bitwise_xor.reduce(y, axis=1)
            y = mul(y, alpha)
        # Polynomial part of D*f. All coefficients strictly above grade m-1 vanish.
        p = pmul(locator, raw[:m][::-1])[m:]
        all_raw[:, loc] = raw
        all_d[N-m:, loc] = locator
        all_p[N-m:, loc] = p
    return all_raw, all_d, all_p, cases


def endpoint_orders(x, out, spec):
    z = lin(jet_matrix(N), x).reshape(N, 2, -1)
    left = first(z.any(axis=1))
    pad = first(out[:N+1] != 0)
    right = -np.ones_like(left)
    for k, loc in groups(pad):
        d, a = qb(out[k:N+1, loc]), qb(out[N+1+k:, loc])
        for sub, _, t, _, _ in peel(d, a, 0, False, Book()):
            right[loc[sub]] = ordq(t)
    observed = {'front': Counter(), 'back': Counter()}
    for p, (m, e, side) in enumerate(spec):
        assert pad[p] == N-m
        assert (left if side == 'front' else right)[p] == e
        observed[side][str(2*e+1)] += 1
    assert all(len(v) == 18 for v in observed.values())
    return {k:dict(v) for k,v in observed.items()}


def reject_invalid():
    result = {}
    for case in ('late', 'zero', 'infinity'):
        if case == 'late':
            f = zeros(2*N, 1)
            f[-2] = 1
        else:
            d = np.array([[0], [1]] if case == 'zero' else [[1], [0]], Z)
            f = window(d, unit(1), 0, N).reshape(2*N, 1)
        try:
            forward(lin(moment_matrix(N), f), Book(), {})
        except ValueError as ex:
            result[case] = str(ex)
        else:
            raise AssertionError(case)
    return result


def same_head_witness():
    """Nonlocality at degree 20, on the rational interpolation chart only.
    Find a perturbation of A divisible by q^4 preserving (A/D)[20:24].
    The unconsumed suffix, entire D, four low jets and defect agree.
    """
    i = 20
    # D=(X+1)^20. All intermediate charts with gcd(D,A)=1 are admitted.
    dm = unit(1)
    for _ in range(i):
        dm = pmul(dm, unit(2).T)
    d = qb(dm)
    basis = np.vstack((zeros(8, i-8), np.eye(i-8, dtype=Z)))
    test = window(np.repeat(d, i-8, axis=1), basis, i, i+4).reshape(8, -1)
    joint = np.vstack((test, basis)).copy()
    n = 0
    for r in range(8):
        kk = np.flatnonzero(joint[r, n:])
        if not len(kk):
            continue
        lead = n + int(kk[0])
        joint[:, [n, lead]] = joint[:, [lead, n]]
        joint[:, n] = mul(joint[:, n], inv[joint[r, n]])
        multipliers = joint[r].copy()
        multipliers[n] = 0
        joint ^= mul(joint[:, n:n+1], multipliers)
        n += 1
    assert not joint[:8, n:].any()
    a0 = zeros(i, 1)
    a0[0] = 1
    for vec in joint[8:, n:].T:
        for scalar in (1, 2, 3, 5, 13):
            a = np.hstack((a0, a0 ^ mul(scalar, vec[:, None])))
            if not np.bitwise_xor.reduce(mono(a), axis=0).all():
                continue
            d2 = np.repeat(d, 2, axis=1)
            equal(hat(a[:, :1], 4), hat(a[:, 1:], 4))
            v = window(d2, a, i, i+4)
            equal(v[:, :, :1], v[:, :, 1:])
            delta = np.zeros((4, 2, 2), Z)
            scal = np.zeros(2, Z)
            for loc, _, _, t, c in peel(d2, a, 4, False, Book()):
                delta[:, :, loc] = t
                scal[loc] = c
            if scal[0] != scal[1] or (delta[:, :, 0] == delta[:, :, 1]).all():
                continue
            for seed in range(1, 28):
                tail4 = np.repeat(np.arange(seed, seed+8, dtype=Z)[:, None], 2,
                                  axis=1).reshape(4, 2, 2)
                err = v ^ tail4
                if not err[0].any(axis=0).all():
                    continue
                z = zseries(d2, err, Book())
                equal(z[:, :, :1], z[:, :, 1:])
                f = transport(z, delta, scal, Book())
                for ix, _, _, streamed, coef in peel(d2, a, 4, False, Book(), z):
                    equal(f[:, :, ix], mul(streamed, inv[squares[coef]]))
                if (f[:, :, 0] == f[:, :, 1]).all():
                    continue
                r = zeros(2*(i+4)+1, 2)
                for sub, h, out in next_columns(d2, a, tail4, 4, err, 0, Book()):
                    if h != 4:
                        break
                    r[:, sub] = out
                else:
                    nd, na = pair(r, i+4)
                    want = np.concatenate((window(d2, a, 0, i), tail4))
                    equal(window(nd, na, 0, i+4), want)
                    return dict(input_grade=i, output_grade=i+4, rank=n, D_X=dm[:, 0].tolist(),
                                A_X=mono(a).T.tolist(), raw_suffix_first_four=tail4[:, :, 0].tolist(),
                                z=z[:, :, 0].tolist(), delta=delta.transpose(2, 0, 1).tolist(),
                                local_f=f.transpose(2, 0, 1).tolist(),
                                c=scal.tolist(), verified_both_lifts=True,
                                domain='Algebraic chart only. Repeated root, not a public data row.')
    raise AssertionError('no nonlocal correction witness')

def tri(n):
    if n < 2:
        return n
    return n-1 + tri(n//2) + tri(n - n//2)


def extension_lin(m, x):
    return lin(m, x.reshape(len(x), -1)).reshape(len(m), 2, -1)


def middle_series(num, denominator, n):
    """Divided triangular solve. Cross terms are transposed products."""
    w = denominator.shape[-1]
    den = np.zeros((n, 2, w), Z)
    x = np.zeros_like(den)
    den[:min(n, len(denominator))] = denominator[:n]
    x[:min(n, len(num))] = num[:n]
    inv0 = recip(den[0])
    count = 0

    def solve(offset, length):
        nonlocal count
        if length == 1:
            x[offset] = ext(x[offset], inv0)
            count += 1
            return
        k = length//2
        solve(offset, k)
        v, vi = vand(length-1)
        low = extension_lin(v[:, :k], x[offset:offset+k][::-1])
        filt = extension_lin(vi.T, den[1:length])
        x[offset+k:offset+length] ^= extension_lin(v[:, :length-k].T, ext(low, filt))
        count += length-1
        solve(offset+k, length-k)

    solve(0, n)
    assert count == tri(n)
    return x


def composed(out):
    """Independent inverse from the same monic terminal pair."""
    d, a = pair(out, N)
    x = middle_series(hat(qb(a)), hat(qb(d)), N)
    return lin(moment_matrix(N), x.reshape(2*N, -1))


def pencil_proof():
    # Check all four formulas against independent F minor and nullspace
    # conditions, including rank deficiencies and a vanishing leading term.
    w = 512
    x = np.arange(8*w, dtype=Z).reshape(8, w)
    x = inv[x ^ squares[(x*17+33) % 4096]]
    ans = {}
    for h in range(1, 5):
        m = x[:2*h].copy()
        m[:, :2*h] = np.eye(2*h, dtype=Z)
        m[:, -1] = 0
        u = pencil(m)
        v = numerator(u, m)
        for k in range(h):
            assert not np.bitwise_xor.reduce(mul(u, m[k:k+h+1]), axis=0).any()
        # Polynomial remainder by an independently implemented long division.
        qh = monomial_matrix(2*h+1)[:, -1:]
        rem = pmul(lin(twist(h), m), u)
        for row in range(len(rem)-1, 2*h-1, -1):
            rem[row-2*h:row+1] ^= mul(qh, rem[row].copy())
        assert not rem[h:].any()
        equal(v, rem[:h])
        # Every coefficient is the matching signed maximal minor (signs
        # are all plus). This check works even when all of them vanish.
        from itertools import permutations
        for omit in range(h+1):
            z = np.zeros(w, Z)
            for cols in permutations([k for k in range(h+1) if k != omit]):
                term = m[cols[0]]
                for k in range(1, h):
                    term = mul(term, m[k+cols[k]])
                z ^= term
            equal(z, u[omit])
        ok = qb(u)[:2].any(axis=0)
        ans[str(h)] = dict(rows=w, all_maximal_minors=True, rem_checked=True,
                           normal=int(ok.sum()), no_unit=int((~ok).sum()),
                           normal_leading_zero=int((ok & (u[-1] == 0)).sum()))
    return ans


def compact_numbers(cnt):
    return {str(k): int(x) for k, x in sorted(cnt.items())}


def audit_edges(out):
    """Decode odd jump widths only for validation of directed inputs."""
    pad = first(out[:N+1] != 0)
    counts, four = Counter(), Counter()
    for z, group in groups(pad):
        n = N-z
        d, a = qb(out[z:N+1, group]), qb(out[N+1+z:, group])
        for _, _, t, _, _ in peel(d, a, 0, False, Book()):
            for row in t.T:
                i = 0
                path = []
                while i < n:
                    e = int(np.flatnonzero(row[2*i:])[0]//2)
                    h = 2*e+1
                    counts[h] += 1
                    path.append(h)
                    i += h
                assert i == n
                path.reverse()
                limits = np.cumsum([0]+path)
                for k in range(0, n-3, 4):
                    if k in limits and k+4 in limits:
                        start = int(np.argmax(limits == k))
                        end = int(np.argmax(limits == k+4))
                        four['+'.join(map(str, path[start:end]))] += 1
    return dict(odd=compact_numbers(counts), grid_four=compact_numbers(four))


def evaluate():
    rows, p = j.dw.data()
    data = j.data6()
    assert rows.shape == (103078, 106) and p.shape == (103078, 35)
    results, offset = {}, 0
    expert_path = None
    for name in ('historical', 'directed', 'synthetic', 'weighted'):
        artificial = (name == 'synthetic')
        if artificial:
            gen, dd, pp, spec = synthetic()
            src = gen.T
        else:
            src = data[j.COHORTS[name]]
        w = len(src)
        fwd = Book()
        rev = Book()
        cnt = Counter()
        hashes = {k:hashlib.sha256() for k in ('raw', 'pair', 'reverse', 'composed')}
        cut_hash = hashlib.sha256()
        for lo in range(0, w, 4096):
            hi = min(w, lo+4096)
            raw = src[lo:hi, :70].T.astype(Z)
            ft, rt = {}, {}
            out = forward(raw, fwd, ft)
            if artificial:
                validate(raw, out, dd, pp)
            else:
                sl = slice(offset+lo, offset+hi)
                validate(raw, out, rows[sl, :36].T.astype(Z), p[sl].T.astype(Z))
            back = reverse(out, rev, rt)
            equal(back, raw)
            assert ft == rt
            for i, (n, digest, _) in sorted(ft.items()):
                cnt[i] += n
                cut_hash.update(bytes.fromhex(digest))
            direc = composed(out)
            equal(direc, raw)
            for k, x in zip(hashes, (raw, out, back, direc)):
                hashes[k].update(j.canonical_bytes(x))
            if name == 'weighted':
                if expert_path is None:
                    # Post-selection is used for the operation diagnostic only.
                    idx = np.flatnonzero(out[0])
                    if len(idx):
                        x = raw[:, idx[:1]]
                        f1, r1 = Book(True), Book(True)
                        ff, rr = {}, {}
                        o = forward(x, f1, ff)
                        equal(o, out[:, idx[:1]])
                        equal(reverse(o, r1, rr), x)
                        assert ff == rr and sorted(ff) == list(range(0, N, 4))+[N]
                        for grade, (_, _, actual) in ff.items():
                            # Byte-exact comparison against the same lane of the
                            # independent long-division batch at every cut.
                            count, _, original = ft[grade]
                            items = np.frombuffer(original, '<u4', count=count)
                            pos = int(np.flatnonzero(items == idx[0])[0])
                            start = 4*count + 142*pos
                            assert actual[4:] == original[start:start+142]
                        expert_path = dict(row=lo+int(idx[0]), forward=f1.values(), reverse=r1.values(),
                                           fast_windows_match_batch=True)
                if (hi % 20480 == 0):
                    print(name, hi, flush=True)
        for k, value in fwd.events.items():
            if k.startswith('edge_') or k in ('visits', 'pad_positions'):
                assert rev.events[k] == value
        assert sum(cnt.values()) == w + fwd.events['visits']
        assert fwd.events['stops'] == w
        assert fwd.events['stripped'] == fwd.events['lifted']
        assert rev.events['stripped'] == rev.events['lifted']
        assert fwd.events['pencil_4'] == sum(x for k, x in fwd.events.items()
                  if k.startswith('edge_') and int(k[-2:])-int(k[-5:-3]) == 4)
        sha = {k:d.hexdigest() for k,d in hashes.items()}
        assert sha['raw'] == sha['reverse'] == sha['composed']
        item = dict(rows=w, boundary_matches=sum(cnt.values()), at_degree=compact_numbers(cnt),
                    sha256=sha, boundary_sha256=cut_hash.hexdigest(), transitions=dict(fwd.events),
                    visits_back=rev.events['visits'], value_errors=0, boundary_errors=0,
                    reverse_errors=0, composed_errors=0, checked_monic_D_and_twisted_A=True)
        if name != 'weighted':
            item['jump_audit'] = audit_edges(out)
        else:
            assert w == 102400
        if artificial:
            item['prescribed_orders'] = endpoint_orders(gen, out, spec)
        else:
            offset += w
        results[name] = item
        print(name, 'rows', w, 'direct4', fwd.events['pencil_4'],
              '16 to 20', fwd.events['edge_16_20'], 'cut matches', sum(cnt.values()), flush=True)
    assert offset == 103078
    return results, expert_path

def projected(one):
    # This prices a real full-degree trajectory, not its coherent selector.
    # No cost from a different port or different qubit count is credited.
    f = one['forward']['arithmetic']['T']
    b = one['reverse']['arithmetic']['T']
    plain = price(Counter(E=tri(N), IE=1))
    for direction in ('forward', 'reverse'):
        for primitive, total in one[direction]['arithmetic'].items():
            assert sum(v[primitive] for v in one[direction]['by_start'].values()) == total
    parts = one['forward']['parts']
    lift_strip = parts['lift_product']['T']+parts['strip_product']['T']
    assert lift_strip > 83000
    assert parts['pencil']['F'] == 8*33+15
    assert parts['numerator']['F'] == 8*8+6
    edge = dict(forward=one['forward']['by_start']['16'], reverse=one['reverse']['by_start']['20'])
    edge['both_T'] = edge['forward']['T']+edge['reverse']['T']
    one.update(edge_16_20=edge, sum_same_cuts_T=f+b, sum_composed_T=f+plain['T'],
               composed_inverse=plain, strip_and_lift_products_only_T=lift_strip)
    return dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
        budget_T=83000, requested_Q=889, achieved=False, units_T=dict(F=42, E=99, IF=102, IE=228),
        single_full_degree_path=one,
        word_model='One actual degree-35 lane. No sample-weight averaging or coherent branch pricing. '
                   'Dense variable polynomial product of output length L costs L products by evaluation. '
                   'The word simulator can use schoolbook multiplication for the same coordinates. '
                   'Public F-linear maps and Frobenius are free. The diagnostic actually uses the transposed '
                   'quotient for prediction and return, long division on local jets.',
        logical_widths_F=dict(input=70, data_cut=71, terminal=71, persistent_transport_additional=0,
            stream_den_up_to=6, stream_num_up_to=6, short_z=8, short_moments=8, short_UV=9,
            max_odd_digit=36, max_jump_z=36, quotient_scratch_up_to=70, denominator_hat_up_to=72),
        missing=['No coherent control, physical erasure, sign accounting, routing or gate simulation.',
                 'The cut fits. No in-place realization of the prediction or the local scratch at 889 Q.',
                 'No integration with K recovery, terminal phase or external verifier.'])


def main():
    # Reconcile the schoolbook q-basis reference with the priced product.
    sample = inv[np.arange(36*73, dtype=Z).reshape(36, 73)]
    checks = 0
    for degree in range(1, N+1):
        for h in range(1, degree+1, 2):
            left = sample[:degree+1-h]
            right = sample[-1:-h-2:-1]
            equal(times_digit(left, right), qb(vmul(mono(left), mono(right))))
            checks += 1
    proof = pencil_proof()
    print('pencils', proof, flush=True)
    witness = same_head_witness()
    print('nonlocal correction', witness['delta'], flush=True)
    invalid = reject_invalid()
    cohorts, one = evaluate()
    proj = projected(one)
    verified = dict(license='Apache-2.0', scope='Fixed public DQI. Arithmetic, not gates.',
        runner=r'python -I -B ..\guard.py check.py', F_bits=12, E_bits=24,
        data_cut_F=71, entry='70 moments, no auxiliary input',
        exit='monic D*,A* with X padding. A=q^35 P+H D.',
        degree_grid=[0,4,8,12,16,20,24,28,32,35],
        max_short_reciprocal_terms=3, retained_second_column=False, retained_prefix=False,
        ephemeral_factoring='One tape replaces the shrinking old pair. No tape crosses an interpolation cut.',
        product_shapes=checks, product_rows_per_shape=73, pencil_tests=proof, nonlocal_witness=witness, rejected=invalid, cohorts=cohorts,
        gates=False, same_cut_reverse=True, composed_reverse=True, cut_comparison='exact bytes',
        correction_mode='Apply z <- z + t^s z^2/(p*b+t^s z) for s<r. No persistent Delta.')
    example = proj['single_full_degree_path']
    hand = dict(name='max_defect', license='Apache-2.0', build=False, net_saving=None,
        new_score=None, full_T=None, full_Q=None, runner=verified['runner'],
        result='Direct 4x4 Hankel pencil, three local reciprocal terms, exact two-way interpolation cuts.',
        scope=verified['scope'], entry=verified['entry'], exit=verified['exit'],
        cohorts={key:dict(rows=v['rows'], matches=v['boundary_matches'], direct4=v['transitions']['pencil_4'],
                    edge16_20=v['transitions'].get('edge_16_20', 0), sha256=v['sha256']) for key,v in cohorts.items()},
        projected_example_T=dict(forward=example['forward']['arithmetic']['T'],
            inverse_cuts=example['reverse']['arithmetic']['T'], roundtrip_cuts=example['sum_same_cuts_T'],
            roundtrip_composed=example['sum_composed_T'], products_only=example['strip_and_lift_products_only_T']),
        edge_16_20_example=example['edge_16_20'], budget_met=False, missing=proj['missing'])
    for filename, obj in (('receipt.json', dict(VERIFIED=verified, PROJECTED=proj)), ('handoff.json', hand)):
        Path(filename).write_text(json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False,
                                  allow_nan=False)+'\n', encoding='utf-8')
    print('PROJECTED example', hand['projected_example_T'], flush=True)


if __name__ == '__main__':
    main()
