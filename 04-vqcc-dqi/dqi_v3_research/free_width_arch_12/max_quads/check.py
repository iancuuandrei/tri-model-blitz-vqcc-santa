# SPDX-License-Identifier: Apache-2.0
r"""Only the fixed public DQI instance. In max_quads use python -I -B ..\guard.py check.py.
New word algorithm and structural accounting, no gate synthesis.
Arrays hold independent columns. No history is passed to the return path.
"""
from pathlib import Path
import sys
import hashlib
import json
from functools import cache
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "free_width_arch_11" / "chair"))
import fold as j

N, K = 35, 2048
Z = np.int32
mul, sq, inv = j.mul, j.sq, j.I
kap = mul(K, np.arange(4096, dtype=Z))


def zeros(*shape):
    return np.zeros(shape, dtype=Z)


def check(a, b):
    if not np.array_equal(a, b):
        raise AssertionError((a.shape, b.shape, np.argwhere(a != b)[:6]))


def parts(v):
    for value in np.unique(v):
        yield int(value), np.nonzero(v == value)[0]


def leading(v):
    nz = v != 0
    return np.where(nz.any(0), nz.argmax(0), len(v)) if len(v) else zeros(v.shape[-1])


def order(x):
    return leading(x[:, 0] | x[:, 1])


def conj(x):
    return np.stack((x[..., 0, :] ^ x[..., 1, :], x[..., 1, :]), axis=-2)


def product(x, y):
    p, q = x[..., 0, :], x[..., 1, :]
    u, v = y[..., 0, :], y[..., 1, :]
    a = mul(p, u)
    return np.stack((a ^ kap[mul(q, v)], a ^ mul(p ^ q, u ^ v)), axis=-2)


def square(x):
    b = sq(x[..., 1, :])
    return np.stack((sq(x[..., 0, :]) ^ kap[b], b), axis=-2)


def recip(x, total=False):
    a, b = x[0], x[1]
    nu = sq(a) ^ mul(a, b) ^ kap[sq(b)]
    assert total or nu.all()
    return mul(conj(x), inv[nu])


# Public linear maps. First index is the output word.
def linear(f, x):
    y = zeros(len(f), x.shape[1])
    for b in range(0, len(f), 4):
        y[b:b+4] = np.bitwise_xor.reduce(
            mul(f[b:b+4, :, None], x[None, :, :]), axis=1)
    return y


def gauss(f):
    n = len(f)
    u = np.column_stack((f, np.eye(n, dtype=Z)))
    for i in range(n):
        pos = i + np.flatnonzero(u[i:, i])[0]
        u[[i, pos]] = u[[pos, i]]
        u[i] = mul(u[i], inv[u[i, i]])
        coeff = u[:, i].copy()
        coeff[i] = 0
        u ^= mul(coeff[:, None], u[i])
    check(u[:, :n], np.eye(n, dtype=Z))
    return u[:, n:]


def qtimes(x, exponent=1):
    for _ in range(exponent):
        y = zeros(len(x)+2, x.shape[1])
        y[2:] = x
        y[1:-1] ^= x
        y[:-2] ^= kap[x]
        x = y
    return x


def qsplit(x, exponent):
    # successive two-word q-adic remainders then the ordinary quotient
    y = x.copy()
    for lo in range(0, 2*exponent, 2):
        for i in range(len(y)-1, lo+1, -1):
            y[i-1] ^= y[i]
            y[i-2] ^= kap[y[i]]
    return y


@cache
def jet(n, length, weight=0):
    # column i: (1+t)^weight (theta + theta_bar t)^i (1+t)^(-i)
    # Multiply successive columns by X = theta + t/(1+t).
    y = zeros(length, 2, n)
    for k in range(length):
        if k & weight == k:
            y[k, 0, 0] = 1
    for i in range(1, n):
        y[:, 0, i] = kap[y[:, 1, i-1]]
        y[:, 1, i] = y[:, 0, i-1] ^ y[:, 1, i-1]
        y[1:, :, i] ^= np.bitwise_xor.accumulate(y[:-1, :, i-1], axis=0)
    return y.reshape(2*length, n)


@cache
def digit_map(l):
    return gauss(jet(2*l, l, 2*l-1))


@cache
def input_maps():
    # H = [Q^35 f]_+, f = sum moments[i]/X^(i+1)
    polynomial = qtimes(np.ones((1, 1), dtype=Z), N)[:, 0]
    h = zeros(70, 70)
    for r in range(70):
        h[r, :70-r] = polynomial[1+r:]
    coeff = linear(jet(70, N), h).reshape(N, 2, 70)
    basis = np.bitwise_xor.accumulate(coeff, axis=0).reshape(70, 70)
    return basis, gauss(basis), polynomial


class Counts:
    """Direct word products and inverses, and a separate interpolated tariff."""
    def __init__(self, size):
        self.size = size
        self.entries = {}

    def add(self, idx, tag, products, inversions=0, alternate=None):
        if tag not in self.entries:
            self.entries[tag] = zeros(self.size, 3)
        if alternate is None:
            alternate = products
        self.entries[tag][idx] += np.array([products, inversions, alternate], dtype=Z)

    def totals(self):
        return {k: list(map(int, np.sum(v, axis=0))) for k, v in self.entries.items()}

    def per_case(self):
        return sum(self.entries.values(), zeros(self.size, 3))


# Prefix transform. On a failed trial restore all three inputs, then do a
# single step. The dummy factor 1 only protects the failed second pivot.
def head(s, ctr, idx, back=False):
    ctr.add(idx, 'three_heads', 21, 3)
    if not back:
        a = recip(s[0])
        last = product(square(a), s[2] ^ product(a, square(s[1])))
        b = recip(product(square(a), s[1]) ^ conj(a), True)
        b1 = b.copy()
        b1[0] ^= (b[0] | b[1]) == 0
        c = recip(product(square(b1), last) ^ conj(b1), True)
        return np.stack((a, b, c))
    a, b, c = s
    b1 = b.copy()
    b1[0] ^= (b[0] | b[1]) == 0
    w = recip(c, True) ^ conj(b1)
    v = recip(b1)
    w = product(w, square(v))
    v ^= conj(a) ^ (((b[0] | b[1]) == 0)[None, :] * np.array([[1], [0]], dtype=Z))
    u = recip(a)
    w = product(square(u), w ^ product(u, square(v)))
    return np.stack((u, product(square(u), v), w))


def trace_mix(a, b):
    # 1+Tr(a bar(b)) in F
    return 1 ^ mul(a[0], b[1]) ^ mul(a[1], b[0])


def open_frame(d, ctr, idx):
    # Registers (a,b,c,0) -> (h,l,f,g), first column top and preceding top.
    a, b, c = d
    g = trace_mix(a, b)
    l = product(a, b)
    h = a ^ product(conj(c), l) ^ mul(c, g)
    f = product(c, l)
    ctr.add(idx, 'cubic_frame', 13)
    return (h, l, f, g)


def close_frame(q, ctr, idx):
    h, l, f, g = q
    c = product(f, recip(l))
    a = h ^ mul(c, g) ^ product(conj(c), l)
    b = product(l, recip(a))
    assert not (g ^ trace_mix(a, b)).any()
    ctr.add(idx, 'cubic_frame', 19, 2)
    return np.stack((a, b, c))


def polynomial(q):
    h, l, f, g = q
    return np.stack((f, h, conj(h), conj(f)))


def previous(q):
    h, l, f, g = q
    return np.stack((l, np.stack((g, np.zeros_like(g))), conj(l)))


@cache
def border_maps(n):
    # J/(1+t) has the prescribed 3 low t coefficients. Repack the
    # tail once. Then the entire boundary lies in three real F words.
    lift = np.bitwise_xor.accumulate(jet(6, n+3).reshape(n+3, 2, 6), axis=0)
    invhead = gauss(lift[:3].reshape(6, 6))
    shift = linear(lift[3:].reshape(2*n, 6), invhead)
    # Map degrees 6,7,8 of the ordinary product to [quotient]/(1+t)^4.
    top = qsplit(np.vstack((zeros(6, 3), np.eye(3, dtype=Z))), 3)[6:]
    put = linear(jet(3, n), top).reshape(n, 2, 3)
    for i in range(4, n):
        put[i] ^= put[i-4]
    return shift, invhead[3:], put.reshape(2*n, 3)


def repack(p, u):
    if not len(u):
        return u
    y = linear(border_maps(len(u))[0], p.reshape(6, -1))
    return u ^ y.reshape(u.shape)


def top_tap(a, b, c, ctr, idx):
    # lambda_a + lambda_c + lambda_a lambda_b lambda_c. Use a[0] dirty.
    dirty = a[0].copy()
    out = a[1] ^ c[1] ^ mul(dirty, c[1])
    dirty ^= mul(a[1], b[1])
    out ^= mul(dirty, c[1])
    dirty ^= mul(a[1], b[1])
    check(dirty, a[0])
    ctr.add(idx, 'borrowed_tap', 4)
    return out


def two_taps(q):
    h, l, f, g = q
    return linear(digit_map(2)[1:3], np.vstack((f, h)))


def cliff(q, z, ctr, idx):
    # Store F_X[1:3] while g is live. Replace g by F_X[3] only after
    # unframing. No full t-prefix and frame coexist across this operation.
    u = two_taps(q)
    abc = close_frame(q, ctr, idx)
    k = top_tap(*abc, ctr, idx)
    raw = head(abc, ctr, idx, True)
    _, to_j, put = border_maps(len(z))
    p, r, s = linear(to_j, raw.reshape(6, -1))
    high_6 = mul(u[0], s) ^ mul(u[1], r) ^ mul(k, p)
    high_7 = mul(u[1], s) ^ mul(k, r)
    high_8 = mul(k, s)
    hi = np.stack((high_6, high_7, high_8))
    # In a shear each product can be sent straight to its public image.
    z ^= linear(put, hi).reshape(z.shape)
    ctr.add(idx, 'cliff_products', 6)
    abc = head(raw, ctr, idx)
    k ^= top_tap(*abc, ctr, idx)
    assert not k.any()
    q = open_frame(abc, ctr, idx)
    u ^= two_taps(q)
    assert not u.any()
    return q, z


@cache
def binary_chart(n, w):
    # (1+t)^w * sum (u_i+X v_i) Q^i in the t basis.
    # X=theta+t/(1+t), Q=t/(1+t)^2. Every matrix entry is 0 or 1.
    mat = zeros(2*n, 2*n)
    for i in range(n):
        exponent = w-2*i
        for j0 in range(n-i):
            if (j0 & exponent) == j0:
                mat[2*(i+j0), 2*i] ^= 1
                mat[2*(i+j0)+1, 2*i+1] ^= 1
            if j0 and ((j0-1) & (exponent-1)) == j0-1:
                mat[2*(i+j0), 2*i+1] ^= 1
    assert np.tril(mat, -1).sum() == mat.sum()-2*n and np.diag(mat).all()
    return tuple(np.flatnonzero(row[:i]) for i, row in enumerate(mat))


def chart(z, w, undo):
    # Unit lower triangular. Reading from the low end performs the solve.
    terms = binary_chart(len(z), w)
    y = z.reshape(2*len(z), -1).copy()
    for i in (range(len(terms)) if undo else reversed(range(len(terms)))):
        row = terms[i]
        if len(row):
            y[i] ^= np.bitwise_xor.reduce(y[row], axis=0)
    return y.reshape(z.shape)


def sweep(v, f, divide, ctr, idx):
    # Public charts conjugate this multiplication to a three-diagonal
    # product in powers of Q. The off-diagonal rank is 3 + one carry.
    n = len(v)
    t = linear(digit_map(2), f[:2].reshape(4, -1))
    a, b, c, d = qsplit(t, 1)
    g = np.stack((a, b))
    p = chart(v, 3 if divide else 0, True)
    e = kap[d] ^ b
    r = c ^ d
    if not divide:
        # Descending update, vectorized on old entries.
        y = product(p, g)
        m = mul(c, p[:-1, 0])
        y[1:, 0] ^= m ^ mul(e, p[:-1, 1])
        y[1:, 1] ^= m ^ mul(r, p[:-1, 0] ^ p[:-1, 1])
        y[2:, 0] ^= mul(d, p[:-2, 1])
    else:
        y = p
        beta = recip(g)
        for i in range(n):
            if i:
                u, w = y[i-1]
                m = mul(c, u)
                y[i, 0] ^= m ^ mul(e, w)
                y[i, 1] ^= m ^ mul(r, u ^ w)
                if i > 1:
                    y[i, 0] ^= mul(d, y[i-2, 1])
            y[i] = product(y[i], beta)
    price = 3*n+3*(n-1)+max(n-2, 0)+3*int(divide)
    ctr.add(idx, 'cubic_triangles', price, int(divide))
    return chart(y, 0 if divide else 3, False)


def invert_series(v, ctr, idx, back=False, capture=None):
    """Normalized unit powered to 255. Different addition chain on return."""
    n = len(v)
    assert 0 < n <= N
    y = v.copy()
    y[0] = recip(y[0])
    y[1:] = product(y[1:], y[0])
    ctr.add(idx, 'normalize', 3*(2*n-1), 1)
    if capture:
        capture(y, 'normalize')
    for p in ((16, 4, 2) if back else (2, 4, 16)):
        if p >= n:
            continue
        top = (n-1)//p
        u = y[1:top+1]
        for _ in range(p.bit_length()-1):
            u = square(u)
        # Descending y[i] ^= [t^i] (sum_{j>=1} y[j] t^j)^p (1+sum...).
        # Vectorized snapshot only, no old value needed at higher degree.
        z = y.copy()
        z[p::p] ^= u
        price = 0
        for a in range(1, top+1):
            l = n-p*a-1
            if l:
                z[1+p*a:] ^= product(y[1:1+l], u[a-1])
                price += l
        y = z
        ctr.add(idx, 'power_'+str(p+1), 3*price)
        if capture:
            capture(y, 'power_'+str(p+1))
    y[1:] = product(y[1:], y[0])
    if capture:
        capture(y, 'denormalize')
    return y


def splice(v, u):
    # XOR t^(e+1) * G. At degree 1 its middle coordinate is in F.
    e, q = u
    h = e+1
    y = v.copy()
    width = max(0, min(len(v)-h, 3))
    if width:
        y[h:h+width] ^= previous(q)[:width]
    return y


def seal(u, e):
    # Low digit values are reversed, then the e free cells are all zero.
    l = e+1
    code = np.concatenate((u[:l][::-1], zeros(e, 2, u.shape[-1])))
    tail = u[l:].copy()
    n = min(l, len(tail))
    if n:
        tail[:n] ^= conj(code[:n])
    assert (code[e, 0] | code[e, 1]).all()
    return code, tail


def unseal(code, tail):
    e = len(code)//2
    assert len(code) == 2*e+1 and not code[e+1:].any()
    v = np.concatenate((code[:e+1][::-1], tail))
    n = min(e+1, len(tail))
    if n:
        v[e+1:e+1+n] ^= conj(code[:n])
    return v


def merge(q):
    h, l, f, g = q
    return np.vstack((h, l, f, g[None]))


def select_frame(q, sel):
    return tuple(part[..., sel] for part in q)


def quad(abc, tail, cost, idx, observe):
    """Three heads already consumed, V = [F*S]_{>=3}. Fourth may jump."""
    if not len(tail):
        yield idx, abc, tail, None
        return
    q = open_frame(abc, cost, idx)
    v = sweep(tail, polynomial(q), False, cost, idx)
    q, v = cliff(q, v, cost, idx)
    if observe:
        observe('V', merge(q), v)
    for e, sel in parts(order(v)):
        rows = idx[sel]
        sub = select_frame(q, sel)
        if e == len(v):
            yield rows, close_frame(sub, cost, rows), v[..., sel], None
            continue
        assert 2*e+1 <= len(v)
        def probe(z, name):
            assert e == 0
            observe(name, merge(sub), z)
        z = invert_series(v[e:, :, sel], cost, rows,
                          capture=probe if observe else None)
        z = sweep(splice(z, (e, sub)), polynomial(sub), True, cost, rows)
        digit, suffix = seal(z, e)
        yield rows, np.concatenate((close_frame(sub, cost, rows), digit)), suffix, e


def retract(abc, code, rest, cost, idx, observe=None):
    # Cases distinguished entirely by the endpoint in the existing tape.
    if code is None and not len(rest):
        return head(abc, cost, idx, True)
    q = open_frame(abc, cost, idx)
    if code is None:
        assert not rest.any()
        v = rest
    else:
        e = len(code)//2
        y = unseal(code, rest)
        qy = sweep(y, polynomial(q), False, cost, idx)
        yinv = splice(qy, (e, q))
        def probe(z, name):
            if name == 'normalize':
                observe('reverse_normalize', q, z)
        if observe:
            observe('denormalize', q, yinv)
        w = invert_series(yinv, cost, idx, True, probe if observe else None)
        v = np.concatenate((zeros(e, 2, len(idx)), w))
        if observe:
            observe('V', q, v)
    q, v = cliff(q, v, cost, idx)
    old = sweep(v, polynomial(q), True, cost, idx)
    p = head(close_frame(q, cost, idx), cost, idx, True)
    return np.concatenate((p, repack(p, old)))


def extract(s, cost, trace=None):
    batch = s.shape[1]
    tape = linear(input_maps()[0], s).reshape(N, 2, batch)
    cursor = zeros(batch)
    stat = Counter()
    if trace is not None:
        trace('start', tape.reshape(70, batch))
    for k in range(N):
        here = np.flatnonzero(cursor == k)
        if not len(here):
            continue
        x = tape[k:, :, here]
        for e, pos in parts(order(x)):
            rows = here[pos]
            if e == len(x):
                continue
            assert 2*e+1 <= len(x)
            if k % 4 == 0 and not e and len(x) >= 3:
                high = repack(x[:3, :, pos], x[3:, :, pos])
                d = head(x[:3, :, pos], cost, rows)
                valid = ((d[:, 0] | d[:, 1]) != 0).all(axis=0)
                bad = np.flatnonzero(~valid)
                good = np.flatnonzero(valid)
                if len(bad):
                    rolled = head(d[..., bad], cost, rows[bad], True)
                    check(rolled, x[:3, :, pos[bad]])
                    check(repack(rolled, high[..., bad]), x[3:, :, pos[bad]])
                    stat['rolled_probe'] += len(bad)
                if len(good):
                    def watch(name, frame, v):
                        assert len(good) == batch and not len(bad)
                        trace(name, np.vstack((tape[:k].reshape(2*k, batch), frame,
                                               v.reshape(2*len(v), batch))))
                    for ix, block, suffix, gap in quad(
                            d[..., good], high[..., good], cost, rows[good],
                            watch if trace is not None else None):
                        assert len(block)+len(suffix) == N-k
                        tape[k:k+len(block), :, ix] = block
                        tape[k+len(block):, :, ix] = suffix
                        cursor[ix] += len(block)
                        stat[1] += 3*len(ix)
                        if gap is None:
                            stat['triple'] += len(ix)
                        else:
                            stat[2*gap+1] += len(ix)
                            stat['four'] += len(ix)
                            if gap:
                                stat['four_jump'] += len(ix)
                    if trace is not None:
                        trace('block', tape.reshape(70, batch))
                rows = rows[bad]
                if not len(rows):
                    continue
            u = invert_series(tape[k+e:, :, rows], cost, rows)
            block, r = seal(u, e)
            tape[k:k+len(block), :, rows] = block
            tape[k+len(block):, :, rows] = r
            cursor[rows] += len(block)
            stat[len(block)] += len(rows)
            stat['scalar'] += len(rows)
    for k, ix in parts(cursor):
        assert not tape[k:, :, ix].any()
    return tape, cursor, stat


def unextract(code, end, cost, inspect=None):
    work = code.copy()
    cursor = end.copy()
    stat = Counter()
    for n in range(N, 0, -1):
        ids = np.flatnonzero(cursor == n)
        if not len(ids):
            continue
        for e, sel in parts(order(work[:n, :, ids][::-1])):
            h = 2*e+1
            q = n-h
            assert q >= 0
            ix = ids[sel]
            t = work[n:, :, ix]
            triple = n % 4 == 3 and n >= 3
            four = q % 4 == 3
            stop3 = np.zeros(len(ix), bool)
            quad4 = np.zeros_like(stop3)
            if triple:
                stop3 = ((work[n-3:n, 0, ix] | work[n-3:n, 1, ix]) != 0).all(0)
                # With a following step this triple would still be sealed.
                assert (end[ix[stop3]] == n).all()
            if four:
                quad4 = ((work[q-3:q, 0, ix] | work[q-3:q, 1, ix]) != 0).all(0)
            for mode, sub in parts(stop3.astype(Z)+2*quad4):
                rows = ix[sub]
                if mode:
                    start = (q if mode == 2 else n)-3
                    assert start % 4 == 0
                    digits = work[q:n, :, rows] if mode == 2 else None
                    def audit(label, q0, z):
                        prefix = work[:start, :, rows].reshape(2*start, len(rows))
                        inspect(start//4, label, np.vstack((prefix, merge(q0),
                                                          z.reshape(2*len(z), -1))))
                    raw = retract(work[start:start+3, :, rows], digits, t[..., sub],
                                  cost, rows, audit if inspect else None)
                    stat[1] += 3*len(rows)
                    if mode == 2:
                        stat['four'] += len(rows)
                        stat[h] += len(rows)
                        if e:
                            stat['four_jump'] += len(rows)
                    else:
                        stat['triple'] += len(rows)
                else:
                    start = q
                    z = unseal(work[q:n, :, rows], t[..., sub])
                    raw = np.concatenate((zeros(e, 2, len(rows)),
                                          invert_series(z, cost, rows, True)))
                    stat[h] += len(rows)
                    stat['scalar'] += len(rows)
                work[start:, :, rows] = raw
                cursor[rows] = start
                if inspect:
                    assert len(rows) == work.shape[-1]
                    inspect(max(0, start//4-1), 'block' if start else 'start',
                            work.reshape(70, -1))
    assert not cursor.any()
    return linear(input_maps()[1], work.reshape(70, -1)), stat


# Right-to-left column assembly in the ordinary X basis.
@cache
def evaluation(size):
    v = np.ones((size, size), Z)
    alpha = np.arange(size, dtype=Z)
    for j0 in range(1, size):
        v[:, j0] = mul(v[:, j0-1], alpha)
    return v, gauss(v)


def high(d, f, l, interpolate):
    # Quotient of d*(f-f[0]) by Q^l. Constant f[0]*d has no high word.
    n = len(d)+len(f)-2
    if interpolate:
        v, vi = evaluation(n)
        w = linear(vi, mul(linear(v[:, :len(d)], d),
                           linear(v[:, :len(f)-1], f[1:])))
    else:
        w = zeros(n, f.shape[1])
        for i in range(len(d)):
            w[i:i+len(f)-1] ^= mul(d[i], f[1:])
    return qsplit(np.vstack((zeros(1, f.shape[1]), w)), l)[2*l:]


def low(f, d, l, undo):
    # Only the change of chart for d is homogeneous. f is plain X(t).
    scale = linear(jet(len(f), l), f).reshape(l, 2, -1)
    w = linear(jet(2*l, l, 2*l-1), d).reshape(l, 2, -1)
    if undo:
        b = recip(scale[0])
        for i in range(l):
            if i:
                w[i] ^= np.bitwise_xor.reduce(product(scale[1:i+1], w[:i][::-1]), axis=0)
            w[i] = product(b, w[i])
    else:
        for i in range(l-1, -1, -1):
            w[i] = np.bitwise_xor.reduce(product(scale[:i+1], w[:i+1][::-1]), axis=0)
    return linear(digit_map(l), w.reshape(2*l, -1))


def charge_column(cost, ids, n, l, undo):
    if n:
        cost.add(ids, 'tail', n*2*l, 0, n+2*l-1)
        cost.add(ids, 'low', 3*(l*(l+1)//2+int(undo)), int(undo))


def append_column(f, g, record, cost, ids, interpolate):
    e = len(record)//2
    l = e+1
    assert not record[l:].any() and len(f) == len(g)+1
    d = linear(digit_map(l), record[:l][::-1].reshape(2*l, -1))
    n = len(g)
    charge_column(cost, ids, n, l, False)
    if n:
        g = g ^ high(d, f, l, interpolate)
        d = low(f, d, l, False)
        y = qtimes(g, l)
        y[:2*l] ^= d
    else:
        assert (f == 1).all()
        y = d
    return y, qtimes(f, e)


def remove_column(d, a, e, cost, ids, interpolate):
    l = e+1
    split = qsplit(a, e)
    assert not split[:2*e].any()
    f = split[2*e:]
    n = len(f)-1
    assert n >= 0
    charge_column(cost, ids, n, l, True)
    if n:
        g = qsplit(d, l)[2*l:]
        r = d ^ qtimes(g, l)
        assert not r[2*l:].any()
        x = low(f, r[:2*l], l, True)
        g ^= high(x, f, l, interpolate)
    else:
        assert (f == 1).all()
        x, g = d, zeros(0, len(ids))
    dt = linear(jet(2*l, l, 2*l-1), x).reshape(l, 2, -1)
    code = np.concatenate((dt[::-1], zeros(e, 2, len(ids))))
    return f, g, code


def synthesize(tape, end, cost, interpolate=False, trace=None):
    batch = len(end)
    # Layout [remaining code, column D, column A], 71 real words.
    # Inactive slots consume one zero pair by shifting both entries by X.
    # No rotation or digit-order permutation.
    y = np.vstack((tape.reshape(70, batch), np.ones((1, batch), Z)))
    cursor = np.full(batch, N, dtype=Z)
    hist = Counter()
    for k in range(N, 0, -1):
        n = N-k
        now = np.flatnonzero(cursor == k)
        if not len(now):
            continue
        idle = now[k > end[now]]
        if len(idle):
            assert not y[2*k-2:2*k, idle].any()
            assert (y[2*k+n, idle] == 1).all()
            assert not y[2*k+n+1:, idle].any()
            # (X^n,0) -> (X^(n+1),0) by swapping the unit with a blank.
            y[2*k+n-1, idle], y[2*k+n, idle] = y[2*k+n, idle], y[2*k+n-1, idle]
            cursor[idle] -= 1
        ids = now[k <= end[now]]
        if len(ids):
            for e, sel in parts(order(y[:2*k, ids].reshape(k, 2, -1)[::-1])):
                pos = k-2*e-1
                assert pos >= 0
                ix = ids[sel]
                c = y[2*pos:2*k, ix].reshape(2*e+1, 2, -1)
                f, g = y[2*k:2*k+n+1, ix], y[2*k+n+1:, ix]
                d, a = append_column(f, g, c, cost, ix, interpolate)
                y[2*pos:, ix] = np.vstack((d, a))
                cursor[ix] = pos
                hist[2*e+1] += len(ix)
        if trace is not None:
            assert (cursor == k-1).all() and (end == N).all()
            trace('column', y)
    assert not cursor.any() and y[N].all()
    # Endpoint can be deleted from the padded column by X-adic order.
    check(N-leading(y[:36]), end)
    return y, hist


def split_column(output, cost, interpolate=False):
    # No endpoint advice. A zero lower row identifies all the idle steps.
    y = output.copy()
    cursor = zeros(output.shape[1])
    end = np.full(output.shape[1], N, dtype=Z)
    hist = Counter()
    for k in range(N):
        n = N-k
        now = np.flatnonzero(cursor == k)
        if not len(now):
            continue
        padded = ~y[2*k+n+1:, now].any(0)
        idle = now[padded]
        if len(idle):
            assert (y[2*k+n, idle] == 1).all() and not y[2*k:2*k+n, idle].any()
            y[2*k+n, idle], y[2*k+n+1, idle] = y[2*k+n+1, idle], y[2*k+n, idle]
            end[idle] -= 1
            cursor[idle] += 1
        ids = now[~padded]
        if len(ids):
            a = y[2*k+n+1:, ids]
            e0 = leading(qsplit(a, n//2))//2
            for e, sel in parts(e0):
                ix = ids[sel]
                f, g, record = remove_column(y[2*k:2*k+n+1, ix], a[:, sel],
                                              e, cost, ix, interpolate)
                y[2*k:, ix] = np.vstack((record.reshape(4*e+2, -1), f, g))
                cursor[ix] += 2*e+1
                hist[2*e+1] += len(ix)
    assert (cursor == N).all() and (y[-1] == 1).all()
    check(N-leading(output[:36]), end)
    return y[:70].reshape(N, 2, -1), end, hist


def modulus_compare(output, oracle, num):
    d = oracle[:36]
    check(mul(output[:36], d[-1]), mul(d, output[35]))
    v = qtimes(num, N)
    beta = inv[d[-1]]
    for i in range(len(v)-1, N-1, -1):
        v[i-N:i] ^= mul(d[:N], mul(v[i], beta))
    check(mul(output[36:], d[-1]), mul(v[:N], output[35]))
    return np.vstack((d, v[:N]))


def independent_inverse(out):
    # Solve A*=H D* mod Q^35 directly by real q-adic lifting. Neither the
    # digit recurrence nor the public t input map appears in this witness.
    d = out[:36]
    r = np.vstack((out[36:], zeros(1, out.shape[1])))
    ev = jet(36, 1)
    div = recip(linear(ev, d))
    h = zeros(70, out.shape[1])
    for i in range(N):
        z = product(linear(ev, r), div)
        h[2*i:2*i+2] = z
        y = zeros(37, d.shape[1])
        y[:-1] = r ^ mul(d, z[0])
        y[1:] ^= mul(d, z[1])
        y = qsplit(y, 1)
        assert not y[:2].any()
        r[:35] = y[2:]
    for i in range(N-2, -1, -1):
        h[2*i:] ^= np.vstack((zeros(2, out.shape[1]), h[2*i+2:])) ^ qtimes(h[2*i+2:])
    # f = H / Q^35 through degree -70 at infinity; reverse triangular division.
    b = input_maps()[2][::-1]
    s = h[::-1].copy()
    for i in range(70):
        for power in np.flatnonzero(b[1:70-i])+1:
            s[i+power] ^= mul(s[i], b[power])
    return s




def digest(x):
    return hashlib.sha256(j.canonical_bytes(x)).hexdigest()


def summary(c):
    return {str(k): int(c[k]) for k in sorted(c, key=str)}


def power35(t):
    t2 = sq(t)
    v = t2
    for _ in range(4):
        v = sq(v)
    return mul(v, mul(t, t2))


def masks():
    # The inverse scalar can be applied to the dual masks, off circuit.
    x = np.arange(1, 4096, dtype=Z)
    q = power35(sq(x) ^ x ^ K)
    assert q.all()
    b = 1 << np.arange(12, dtype=Z)
    f = mul(q, b[:, None])
    r = mul(inv[q], b[:, None])
    mt = zeros(12, len(x))
    for k in range(12):
        mt[k] = np.sum(((r >> k) & 1)*b[:, None], axis=0)
        parity = f & mt[k]
        for shift in (8, 4, 2, 1):
            parity ^= parity >> shift
        assert np.all((parity & 1) == ((b[:, None] >> k) & 1))
    return dict(nonzero_arguments=len(x), all_transpose_bits=len(x)*144,
                row_masks_sha256=digest(mt), failures=0)


def infinity_gaps(den, num):
    # Independent diagnostic on the oracle only, AFTER the complete return.
    # Work on X-padded polynomials. Stop when the remainder is identically 0.
    z = np.vstack((den, num))
    reports2 = zeros(den.shape[1])
    report = Counter()
    for n in range(N, 0, -1):
        ids = np.flatnonzero(z[N] != 0) if n == N else np.flatnonzero(
            (z[n] != 0) & ~(z[n+1:36] != 0).any(0))
        if not len(ids):
            continue
        for offset, s in parts(leading(z[36:36+n, ids][::-1])):
            ii = ids[s]
            if offset == n:
                continue
            l = n-offset-1
            r = z[:n+1, ii]
            c = z[36:37+l, ii]
            beta = inv[c[l]]
            for k in range(n, l-1, -1):
                r[k-l:k] ^= mul(c[:l], mul(r[k], beta))
                r[k] = 0
            z[:n+1, ii] = r
            z[:l+1, ii] = c
            z[36:36+n, ii] = r[:n]
            report[offset+1] += len(ii)
            if offset == 1:
                reports2[ii] += 1
    return report, int((reports2 > 0).sum())


def roundtrip(s, trace=None, interpolate=False, inspect=None):
    n = s.shape[1]
    forward, backward = Counts(n), Counts(n)
    tape, m, stats = extract(s, forward, trace)
    out, col = synthesize(tape, m, forward, interpolate, trace)
    # Strictly one argument with data on return.
    back, end, reverse = split_column(out, backward, interpolate)
    ret, rstats = unextract(back, end, backward, inspect)
    check(s, ret)
    check(tape, back)
    check(m, end)
    assert col == reverse == Counter({k:v for k, v in stats.items() if isinstance(k, int)})
    assert rstats == stats - Counter(rolled_probe=stats['rolled_probe'])
    check(s, independent_inverse(out))
    assert m.sum() == sum(k*v for k, v in col.items())
    return out, tape, m, ret, stats, forward, backward


def synthetic():
    # Force a chosen jump AFTER i=0,1,2,3 real digits equal to 1.
    # Values of the i-th convergent in X are 0, 1, 1/(1+Q), 1+Q.
    # Solve A == D * convergent mod Q^k and vary a free Q^k coefficient.
    # All genuine inputs below have 35 distinct nonzero support points.
    roots = np.arange(1301, 1301+N, dtype=Z)
    d = np.ones((1, 1), dtype=Z)
    for root in roots:
        d = np.vstack((mul(d, root), zeros(1, 1))) ^ np.vstack((zeros(1, 1), d))
    slopes = np.ones(N, Z)
    for root in roots:
        slopes = mul(slopes, np.where(roots == root, 1, roots ^ root))
    q35 = power35(sq(roots) ^ roots ^ K)
    ref = []
    values = []
    prescribed = []
    for i in range(4):
        for k in range(max(1, i), 18):
            if i == 0:
                u = zeros(36, 1)
            elif i == 1:
                u = d.copy()
            elif i == 2:
                u = d.copy()
                for _ in range(k):
                    u = qtimes(u)
                    u[:36] ^= d
            else:
                u = qtimes(d)
                u[:36] ^= d
            g = qsplit(u, k+1)
            initial = g[:2*k].copy()
            for a in range(k-2, -1, -1):
                new = qtimes(initial[2*a+2:])
                new[:2] ^= initial[2*a:2*a+2]
                initial[2*a:] = new
            for scale in range(17, 100):
                if not g[2*k+1, 0] and g[2*k, 0] == scale:
                    continue
                numerator = zeros(35, 1)
                numerator[:2*k] = initial
                numerator[:2*k+1] ^= qtimes(np.array([[scale]], dtype=Z), k)
                v = zeros(N)
                for c in numerator[::-1, 0]:
                    v = mul(v, roots) ^ c
                if v.all():
                    break
            else:
                raise ArithmeticError('no free numerator')
            ref.append(np.vstack((d, numerator)))
            values.append(mul(v, inv[mul(q35, slopes)]))
            prescribed.append((i, k-i))
    count = len(values)
    w = np.stack(values)
    s = zeros(70, count)
    for h in range(70):
        s[h] = np.bitwise_xor.reduce(w, axis=1)
        w = mul(w, roots)
    out, tape, length, _, stats, _, _ = roundtrip(s, interpolate=True)
    check(out, mul(np.hstack(ref), out[N]))
    assert (length == N).all()
    # Read the synthesized tape as a suffix code and check the prescribed
    # jump location. The forward program never gets this list.
    forced = Counter()
    for j0, (i, e) in enumerate(prescribed):
        p = N
        stack = []
        while p:
            b = int(order(tape[:p, :, j0:j0+1][::-1])[0])
            stack.append(b)
            p -= 2*b+1
            assert p >= 0
        assert stack[::-1][:i+1] == [0]*i+[e]
        if i:
            check(tape[:i, :, j0], np.tile(np.array([[1, 0]], dtype=Z), (i, 1)))
        forced[i+1, 2*e+1] += 1
    assert {h for (_, h) in forced} == set(range(1, 36, 2))
    assert stats['four_jump'] >= 14 and stats['rolled_probe'] > 0
    return dict(inputs=count, support_size=35, stats=summary(stats), failed=0,
                forced_by_position={str(a): sorted(h for u, h in forced if u == a)
                                    for a in range(1, 5)}, moments=digest(s), column=digest(out))


def casebook(name, count, offset, moments, rows, powers):
    raw = moments[j.COHORTS[name]]
    assert len(raw) == count
    dig = {k:hashlib.sha256() for k in ('input', 'return', 'tape', 'column',
                                        'monic_column', 'oracle_monic_column')}
    support, stats, gaps = Counter(), Counter(), Counter()
    total = {'forward':zeros(3), 'inverse':zeros(3)}
    maximum = {'forward':zeros(3), 'inverse':zeros(3)}
    chosen = []
    same = 0
    with_double = 0
    for lo in range(0, count, 4096):
        hi = min(lo+4096, count)
        s = raw[lo:hi, :70].T.astype(Z)
        out, t, m, restored, st, f, b = roundtrip(s)
        # Read-only comparators only after both inverses.
        sl = slice(offset+lo, offset+hi)
        r = rows[sl, :36].T.astype(Z)
        num = powers[sl].T.astype(Z)
        expected = modulus_compare(out, r, num)
        g, double = infinity_gaps(r, num)
        with_double += double
        assert sum(k*v for k,v in g.items()) == m.sum()
        same += int((out[N] == r[N]).sum())
        support.update(map(int, m))
        stats.update(st)
        gaps.update(g)
        for tag, c in [('forward', f), ('inverse', b)]:
            v = c.per_case()
            total[tag] += v.sum(axis=0).astype(Z)
            maximum[tag] = np.maximum(maximum[tag], v.max(axis=0))
        if name == 'weighted':
            sel = (m == N) & ((t[:, 0] | t[:, 1]) != 0).all(axis=0)
            chosen.extend(map(int, lo+np.flatnonzero(sel)))
        for h, data in zip(dig.values(), (s, restored, t.reshape(70, -1), out,
                                          mul(out, inv[out[N]]), mul(expected, inv[expected[N]]))):
            h.update(j.canonical_bytes(data))
    assert dig['input'].digest() == dig['return'].digest()
    assert dig['monic_column'].digest() == dig['oracle_monic_column'].digest()
    if name == 'weighted':
        assert gaps[2] == 731 and max(gaps) == 2
    if name == 'directed':
        assert set(gaps) == set(range(1, 36))
    print(name, count, 'checked', summary(stats), 'regular', len(chosen), flush=True)
    return dict(inputs=count, support=summary(support), reductions=summary(stats),
                before_change_infinity_gaps=summary(gaps), inputs_with_double_gap=with_double,
                same_scale=same,
                differing_scale=count-same, word_mismatches=0, tape_mismatches=0,
                inverse_failures=0, independent_inverse_failures=0,
                sha256={k:h.hexdigest() for k,h in dig.items()},
                dynamic_words={k:v.tolist() for k,v in total.items()},
                component_maxima={k:v.tolist() for k,v in maximum.items()}), chosen



def variables(a):
    x = np.ascontiguousarray(a, dtype='<u2').view(np.uint8)
    bits = np.unpackbits(x.reshape(len(a), -1, 2), axis=-1, bitorder='little')[:, :, :12]
    packed = np.packbits(bits.transpose(0, 2, 1), axis=-1, bitorder='little')
    return tuple(int.from_bytes(row, 'little') for row in packed.reshape(-1, packed.shape[-1]))


def enlarge(pivots, values):
    # Echelon form over GF(2) with the observations packed into one integer.
    for value in values:
        while value:
            i = value.bit_length()-1
            if pivots[i]:
                value ^= pivots[i]
            else:
                pivots[i] = value
                break
    return sum(map(bool, pivots))


class RankBook:
    def __init__(self, size):
        self.size = size
        self.stage, self.rows, self.bits, self.bases, self.rk = [], [], [], [], []
        self.edges = {}
        self.groups = 0
        self.expected = {}
        self.observed = set()

    def put(self, name, x):
        assert x.shape[1] == self.size and len(x) in (70, 71)
        if name != 'column':
            self.expected[self.groups, name] = digest(x)
        col = variables(x)
        span = [0]*self.size
        span[-1] = (1 << self.size)-1
        self.rk.append(enlarge(span, col))
        self.stage.append(name)
        self.rows.append(len(x))
        self.bits.append(col)
        self.bases.append(span)

    def visit(self, name, x):
        if name.startswith('power'):
            return
        if name == 'denormalize':
            n = N-4*self.groups-3
            # Reconstruct the genuine start of the independent reverse
            # reciprocal on 1/V, in the same full register.
            y = x.copy()
            z = y[-2*n:].reshape(n, 2, -1)
            z[0] = recip(z[0])
            z[1:] = product(z[1:], z[0])
            # Both normalizations occur BETWEEN V and 1/V. Only one of
            # them belongs on any oriented path.
            self.put('reverse_normalize', y)
        self.put(name, x)
        if name == 'block':
            self.groups += 1

    def match(self, site, label, data):
        assert self.expected[site, label] == digest(data), (site, label)
        assert (site, label) not in self.observed
        self.observed.add((site, label))

    def edge(self, i, j0):
        pair = tuple(sorted((i, j0)))
        if pair not in self.edges:
            self.edges[pair] = enlarge(self.bases[i].copy(), self.bits[j0])
        b = self.edges[pair]-self.rk[i]
        plain = (b+11)//12
        spare = [max(0, (b-(q-12*self.rows[i])+11)//12) for q in (877, 889)]
        return [i, j0, self.edges[pair], b, plain, *spare]

    def count(self, add, extra, undo=False, fused_column=False):
        path = []
        normalization = 'reverse_normalize' if undo else 'normalize'
        hits, synth = 0, 0
        for i, stage in enumerate(self.stage):
            if stage == 'column':
                synth += 1
                if fused_column and synth % 4 and synth < N:
                    continue
            if stage in ('start', 'block', 'column') or stage in add:
                path.append(i)
            if stage == normalization and hits < extra:
                hits += 1
                path.append(i)
        if undo:
            path.reverse()
        edges = [self.edge(x, y) for x, y in zip(path, path[1:])]
        total = [sum(e[i] for e in edges) for i in (4, 5, 6)]
        return dict(words=total, edges=edges)

    def result(self):
        tables = {}
        for tag, add, extra, fused in [
                ('fused_quad_and_fused_column', (), 0, True),
                ('fused_quad', (), 0, False),
                ('one_cut_at_V', ('V',), 0, False),
                ('both_sides_of_reciprocal', ('V', 'denormalize'), 0, False),
                ('also_normalize_first', ('V', 'denormalize'), 1, False),
                ('also_normalize_first_two', ('V', 'denormalize'), 2, False),
                ('also_normalize_first_three', ('V', 'denormalize'), 3, False),
                ('also_normalize_first_four', ('V', 'denormalize'), 4, False),
                ('also_normalize_all', ('V', 'denormalize'), 8, False)]:
            p = self.count(add, extra, False, fused)
            q = self.count(add, extra, True, fused)
            tables[tag] = dict(forward=p, inverse=q,
                               words=[x+y for x, y in zip(p['words'], q['words'])])
        return dict(labels=self.stage, widths_words=self.rows, ranks=self.rk,
                    fields=['from', 'to', 'joint', 'new_bits', 'isolated_words',
                            'words_877_with_carry', 'words_889_with_carry'],
                    columns=['isolated', '877_with_carry', '889_with_carry'],
                    paths=tables)


def ranked(sample, ids):
    book = RankBook(len(ids))
    out, tape, sizes, restored, st, f, b = roundtrip(sample, book.visit, True, book.match)
    assert book.observed == {(i, tag) for i in range(8) for tag in ('V', 'denormalize', 'reverse_normalize', 'block')} | {(0, 'start')}
    assert (sizes == N).all() and st[1] == N*len(ids)
    assert st['four'] == 8*len(ids) and st['triple'] == len(ids)
    test, _ = synthesize(tape, sizes, Counts(len(ids)))
    check(test, out)
    tape2, sizes2, _ = split_column(test, Counts(len(ids)))
    check(tape2, tape)
    check(sizes2, sizes)
    prices = {}
    for key, c in [('forward', f), ('inverse', b)]:
        prices[key] = {k:v[0].tolist() for k,v in c.entries.items()}
        assert (c.per_case() == c.per_case()[0]).all()
        prices[key]['sum'] = c.per_case()[0].tolist()
    print('prices', prices, flush=True)
    stats = book.result()
    stats.update(samples=len(ids), reverse_cuts_matched=len(book.observed),
                 first_row=int(ids[0]), last_row=int(ids[-1]),
                 index_sha256=hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).hexdigest(),
                 input_sha256=digest(sample), output_sha256=digest(out))
    print('ranks', {k:v['words'] for k,v in stats['paths'].items()}, flush=True)
    return stats, prices


def main():
    u, tr = K, 0
    for _ in range(12):
        tr ^= u
        u = int(sq(np.array([u], dtype=Z))[0])
    assert tr == 1
    a, b, _ = input_maps()
    check(linear(a, b), np.eye(70, dtype=Z))
    mask_report = masks()
    extra = synthetic()
    print('forced', extra['inputs'], extra['stats'], flush=True)
    data = j.data6()
    rows, powers = j.dw.data()
    assert rows.shape == (103078, 106) and powers.shape == (103078, N)
    assert all(not x.flags.writeable for x in (rows, powers, data))
    offset, result = 0, {}
    for name, count in [('historical', 14), ('directed', 664), ('weighted', 102400)]:
        result[name], chosen = casebook(name, count, offset, data, rows, powers)
        offset += count
    ids = chosen[:1856]
    assert len(ids) == 1856
    sample = data[j.COHORTS['weighted']][ids, :70].T.astype(Z)
    rank, prices = ranked(sample, ids)
    public = dict(license='Apache-2.0', benchmark='Fixed 35-error public Google VQCC DQI only',
                  data='70 original Laurent coefficients', scope='reversible word maps, no gates',
                  Q_X=[K, 1, 1], absolute_trace=tr, public_matrix_rank=70,
                  map_result='common scalar times X^(35-m) * (D, Q^35 P mod D)',
                  column_only=True, modular_inverse_mod_D=False, full_rows=offset, cohorts=result,
                  extra_distinct_support=extra, mask_transpose=mask_report,
                  tape_capacity_E=35, physical_digit_reversals=0,
                  independent_inverse='real Q-adic lift then division at infinity',
                  word_price_order=['schoolbook_M', 'field_I', 'column_interpolation_M'],
                  regular_weighted_candidates=len(chosen), regular_prices=prices,
                  full_state_binary_rank=rank, all_comparisons_pass=True, gate_check=False)
    bounds = {k:[42*q for q in v['words']] for k,v in rank['paths'].items()}
    limitations = ['coherent variable branch routing and position updates',
                   'reversible field gates and their workspace, including inverse erasure',
                   'HMR phases, cleanup and peak across the integrated circuit',
                   'terminal and physical scan, including classical mask scheduling']
    projection = dict(build=False, new_score=None, net_saving=None, exact_T=None, exact_Q=None,
                      targets=[dict(Q_max=877, T_strict=140000), dict(Q_max=889, T_strict=132000)],
                      target_achieved=False, data_wires=840, frame_wire_count=852,
                      cliff_payload_with_three_extra_words=876, column_wires=852,
                      endpoint_bits=6, cursor_bits=6, cliff_with_cursor_before_field_work=882,
                      column_with_endpoint_and_cursor_before_field_work=864, missing=limitations,
                      model='At listed cuts, each nonlinear primitive yields at most 12 independent binary functions for at least 42 T. Classical input-dependent side information is excluded. Carry variants give all unused wires at each source cut for free.',
                      lower_bound_columns=rank['columns'], round_trip_lower_T=bounds,
                      next_step='Mix the V and reciprocal operations before completing a whole normalized state. The bounds apply only when the indicated full registers exist.')
    handoff = dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
                   method='Real three-word boundary, cubic block in the t chart, suffix-coded tape, first column directly',
                   word_interface=public['map_result'], directly_from_moments=True,
                   samples=offset, extras=extra['inputs'], weighted=result['weighted'],
                   checked_reverse_cuts=rank['reverse_cuts_matched'], rank_rows=rank['samples'],
                   masks=mask_report, regular_prices=prices, cost_fields=public['word_price_order'],
                   exact_Q=None, exact_T=None, target_achieved=False, projected=projection,
                   runner=r'python -I -B ..\guard.py check.py')
    for key, payload in [('receipt.json', {'VERIFIED':public, 'PROJECTED':projection}),
                         ('handoff.json', handoff)]:
        Path(key).write_text(json.dumps(payload, indent=2, allow_nan=False, ensure_ascii=False)+'\n',
                             encoding='utf-8')


if __name__ == '__main__':
    main()



