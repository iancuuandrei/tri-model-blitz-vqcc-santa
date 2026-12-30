# SPDX-License-Identifier: Apache-2.0
r"""Fixed Google DQI 70 -> 36+35 only. Reversible word reference.

The algorithm receives moments alone. A Schur step overwrites its own
conjugate jet with a continuant update. No tape of quotients, pivots,
degree drops or stop flags. All batch selectors are recomputed from words.
Run only as python -I -B ..\guard.py check.py from max_bridge.
"""
from pathlib import Path
import sys
import hashlib
from functools import lru_cache
import json
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / "free_width_arch_11" / "chair"))
import fold as j

N = 35
K = 2048
M, I, SQ = j.mul, j.I, j.sq
D0 = M(K, np.arange(4096, dtype=np.int32))
Z = np.int32


def blank(n, width):
    return np.zeros((n, width), Z)


def equal(x, y):
    assert x.shape == y.shape and np.array_equal(x, y), (
        x.shape, y.shape, np.argwhere(x != y)[:3])


def groups(x):
    for i in np.unique(x):
        yield int(i), np.flatnonzero(x == i)


def first(x):
    if not len(x):
        return np.zeros(x.shape[1], Z)
    nz = x != 0
    return np.where(nz.any(axis=0), nz.argmax(axis=0), len(x))


def degree(x):
    return len(x) - 1 - first(x[::-1])


def unit(width):
    return np.ones((1, width), Z)


def change(t, z):
    # Evaluate a public binary-linear change of coordinates, in small tiles.
    out = blank(len(t), z.shape[1])
    for i in range(0, len(t), 4):
        out[i:i+4] = np.bitwise_xor.reduce(M(t[i:i+4, :, None], z[None, :, :]), axis=1)
    return out


def invert(t):
    n = len(t)
    a = np.hstack((t, np.eye(n, dtype=Z)))
    for i in range(n):
        k = i + int(np.flatnonzero(a[i:, i])[0])
        if i != k:
            a[[i, k]] = a[[k, i]]
        a[i] = M(a[i], I[a[i, i]])
        c = a[:, i:i+1].copy()
        c[i] = 0
        a ^= M(c, a[i])
    equal(a[:, :n], np.eye(n, dtype=Z))
    return a[:, n:]


# Extension E=F[theta]/(theta^2+theta+2048), a+b theta with a first.
# The extension axis is penultimate. All products use three base products.
def emul(c, z):
    a, b = c[..., 0, :], c[..., 1, :]
    u, v = z[..., 0, :], z[..., 1, :]
    au = M(a, u)
    return np.stack((au ^ D0[M(b, v)], au ^ M(a ^ b, u ^ v)), axis=-2)


def esq(c):
    a, b = SQ(c[..., 0, :]), SQ(c[..., 1, :])
    return np.stack((a ^ D0[b], b), axis=-2)


def conjugate(c):
    y = c.copy()
    y[..., 0, :] ^= y[..., 1, :]
    return y


def einv(c):
    a, b = c[0], c[1]
    norm = SQ(a) ^ M(a, b) ^ D0[SQ(b)]
    assert norm.all()
    return M(conjugate(c), I[norm])


def timesq(a, k=1):
    for _ in range(k):
        v = blank(len(a)+2, a.shape[1])
        v[:len(a)] ^= D0[a]
        v[1:-1] ^= a
        v[2:] ^= a
        a = v
    return a


def splitq(a, k=1):
    # In-place public shear. First 2k entries need a second conversion to
    # ordinary monomial coordinates for the remainder modulo Q^k.
    z = a.copy()
    for lo in range(0, 2*k, 2):
        for i in range(len(z)-1, lo+1, -1):
            z[i-1] ^= z[i]
            z[i-2] ^= D0[z[i]]
    return z


def qrem(a, k=1):
    v = splitq(a, k)[:2*k]
    if len(v) < 2*k:
        v = np.vstack((v, blank(2*k-len(v), v.shape[1])))
    for i in range(2*k-4, -1, -2):
        v[i:] = timesq(v[i+2:]) ^ np.vstack((v[i:i+2], blank(2*k-i-2, v.shape[1])))
    return v


def taylor(a, k):
    """H(X(t)) mod t^k, X(t)=theta+t/(1+t). Public matrices only."""
    z = np.zeros((k, 2, a.shape[1]), Z)
    for h in a[::-1]:
        t = np.empty_like(z)
        t[:, 0] = D0[z[:, 1]]
        t[:, 1] = z[:, 0] ^ z[:, 1]
        if k > 1:
            t[1:] ^= np.bitwise_xor.accumulate(z[:-1], axis=0)
        t[0, 0] ^= h
        z = t
    return z


@lru_cache(None)
def basis(what, n, k=0):
    a = np.eye(n, dtype=Z)
    if what == 'input':
        # H is the polynomial part of Q^35 times the Laurent series.
        w = timesq(unit(1), N)[:, 0]
        u = blank(n, n)
        for i in range(n):
            u[:n-i, i] = w[i+1:]
        t = np.bitwise_xor.accumulate(taylor(u, N), axis=0)
        f = t.reshape(n, n)
    elif what == 'digit':
        h = n-1
        assert h % 2 == 1
        z = taylor(a, n//2)
        t = z.copy()
        for i in range(1, len(z)):
            if (i & h) == i:
                t[i:] ^= z[:-i]
        f = t.reshape(n, n)
    elif what == 'jet':
        f = taylor(a, k).reshape(2*k, n)
    elif what == 'grid':
        f = splitq(a, n//2)
    else:
        raise ValueError(what)
    return f


@lru_cache(None)
def inverse_basis(what, n, k=0):
    return invert(basis(what, n, k))


def jets(a, k):
    return change(basis('jet', len(a), k), a).reshape(k, 2, -1)


def from_jets(a):
    n = len(a)*2
    return change(inverse_basis('jet', n, len(a)), a.reshape(n, -1))


def prod(x, y):
    z = blank(len(x)+len(y)-1, x.shape[1])
    for i, v in enumerate(y):
        z[i:i+len(x)] ^= M(x, v)
    return z


def event(cost, ids, key, products, inversions=0):
    if cost is not None:
        cost[key][ids, 0] += products
        cost[key][ids, 1] += inversions


def tally(size):
    return {k: np.zeros((size, 2), np.int32) for k in (
        'schur', 'pair', 'rewrite', 'reciprocal_mod_D', 'divide_Q')}


def reciprocal(u, cost, ids, scale=None):
    """In-place series involution. x0^-1 then powers 3,5,17 of 1+v."""
    x = u.copy()
    x[0] = einv(x[0])
    x[1:] = emul(x[1:], x[0])
    num = 2*(len(x)-1)
    for p in (2, 4, 16):
        if p >= len(x):
            continue
        # The batch gathers before assignment below stand for updates in
        # descending degree. Source indices are strictly below the target.
        top = (len(x)-1)//p
        q = x[1:top+1]
        for _ in range(p.bit_length()-1):
            q = esq(q)
        y = x.copy()
        y[p::p] ^= q
        for h in range(1, top+1):
            m = len(x)-p*h-1
            if m:
                y[1+p*h:] ^= emul(x[1:m+1], q[h-1])
                num += m
        x = y
    if scale is not None:
        x[0] = emul(x[0], scale)
        num += 1
    x[1:] = emul(x[1:], x[0])
    event(cost, ids, 'schur', 3+3*num, 1)
    return x


def digit(x, e, cost, ids):
    """S -> d(X),S'. The e discarded zero extension digits fund Q^e."""
    l = e+1
    assert len(x) >= 2*e+1 and not x[:e].any()
    z = reciprocal(x[e:], cost, ids)
    d = change(inverse_basis('digit', 2*l), z[:l].reshape(2*l, -1))
    v = z[l:]
    c = min(l, len(v))
    if c:
        v[:c] ^= conjugate(z[:l][::-1][:c])
    return d, v


def undigit(d, v, e, cost, ids):
    l = e+1
    dt = change(basis('digit', 2*l), d).reshape(l, 2, -1)
    z = np.concatenate((dt, v))
    c = min(l, len(v))
    if c:
        z[l:l+c] ^= conjugate(dt[::-1][:c])
    head = np.zeros((e, 2, d.shape[1]), Z)
    return np.concatenate((head, reciprocal(z, cost, ids)))


def triangular(d, a, back):
    # d -> d*a mod Q^len(a), in conjugate Taylor coordinates.
    u = jets(d, len(a))
    if back:
        v = einv(a[0])
        for i in range(len(a)):
            if i:
                u[i] ^= np.bitwise_xor.reduce(emul(u[:i], a[i:0:-1]), axis=0)
            u[i] = emul(u[i], v)
    else:
        for i in range(len(a)-1, -1, -1):
            u[i] = np.bitwise_xor.reduce(emul(u[:i+1], a[i::-1]), axis=0)
    return from_jets(u)


def rewrite(a, b, d, back, cost, ids):
    l = len(d)//2
    m = len(b)
    if not m:
        assert (a == 1).all()
        return d, b
    u = jets(a, l)
    # Product quotient omits the constant a[0], since deg(d) < 2*l.
    if back:
        d = triangular(d, u, True)
    low = np.vstack((blank(1, a.shape[1]), a[1:]))
    b = b ^ splitq(prod(low, d), l)[2*l:]
    if not back:
        d = triangular(d, u, False)
    event(cost, ids, 'rewrite', 2*l*m+3*l*(l+1)//2+3*int(back), int(back))
    return d, b


def push(a, b, d, cost, ids):
    e = len(d)//2-1
    dd, v = rewrite(a, b, d, False, cost, ids)
    return np.vstack((dd, blank(len(v), len(a[0])))) ^ timesq(v, e+1), timesq(a, e)


def pop(f, g, e, cost, ids):
    l = e+1
    a = splitq(g, e)[2*e:]
    assert len(a) and not splitq(g, e)[:2*e].any()
    low = qrem(f, l)
    b = splitq(f, l)[2*l:]
    d, b = rewrite(a, b, low, True, cost, ids)
    return a, b, d


def one_lift(s, cost=None, obs=None):
    """Moment -> (X^s*D, X^s*G); only d and e for the current step."""
    w = s.shape[1]
    y = np.vstack((unit(w), change(basis('input', 70), s)))
    used = np.zeros(w, Z)
    stats = Counter()
    ordinary = np.ones(w, bool)
    for m in range(N):
        select = np.flatnonzero(used == m)
        if not len(select):
            continue
        length = N-m
        series = y[2*m+1:, select].reshape(length, 2, -1)
        for e, sel in groups(first((series != 0).any(axis=1))):
            ix = select[sel]
            if e == length:
                continue
            h = 2*e+1
            assert h <= length
            x = series[:, :, sel]
            d, z = digit(x, e, cost, ix)
            f, g = push(y[:m+1, ix], y[m+1:2*m+1, ix], d, cost, ix)
            assert len(g) == m+h
            y[:, ix] = np.vstack((f, g, z.reshape(2*len(z), len(ix))))
            used[ix] += h
            stats[h] += len(ix)
            if e:
                ordinary[ix] = False
        if obs is not None:
            assert (used == m+1).all() and ordinary.all()
            obs.append(y.astype(np.uint16))
    out = blank(71, w)
    for m, ix in groups(used):
        assert not y[2*m+1:, ix].any() and y[m, ix].all() and y[0, ix].all()
        out[N-m:36, ix] = y[:m+1, ix]
        out[71-m:, ix] = y[m+1:2*m+1, ix]
    return out, stats, ordinary & (used == N)


def one_unlift(z, cost=None):
    w = z.shape[1]
    m0 = N-first(z[:36])
    assert (m0 >= 0).all()
    y = blank(71, w)
    for m, ix in groups(m0):
        assert not z[36:71-m, ix].any()
        y[:m+1, ix] = z[N-m:36, ix]
        y[m+1:2*m+1, ix] = z[71-m:, ix]
    stats = Counter()
    for m in range(N, 0, -1):
        ids = np.flatnonzero(m0 == m)
        if not len(ids):
            continue
        grid = change(basis('grid', m), y[m+1:2*m+1, ids])
        for e, ii in groups(first(grid)//2):
            ix = ids[ii]
            h = 2*e+1
            assert h <= m
            f, g, d = pop(y[:m+1, ix], y[m+1:2*m+1, ix], e, cost, ix)
            t = y[2*m+1:, ix].reshape(N-m, 2, len(ix))
            v = undigit(d, t, e, cost, ix)
            m0[ix] -= h
            y[:, ix] = np.vstack((f, g, v.reshape(2*len(v), len(ix))))
            stats[h] += len(ix)
    assert not m0.any() and (y[0] == 1).all()
    return change(inverse_basis('input', 70), y[1:]), stats


def divide_high(b, c):
    """Ordinary polynomial division. High words are the quotient slots."""
    assert len(b) >= len(c) and c[-1].all()
    t = len(c)-1
    x = b.copy()
    top = I[c[-1]]
    for i in range(len(b)-1, t-1, -1):
        if not (c[-1] == 1).all():
            x[i] = M(x[i], top)
        x[i-t:i] ^= M(c[:t], x[i])
    return x[t:], x[:t]


def multiply_high(q, a, r):
    # Low coefficients into r, high triangular product on q itself.
    v = prod(a, q)
    v[:len(r)] ^= r
    return v


def dual(d, g, undo, cost, idx, stats, obs=None):
    """D,G -> D,G^-1 mod D, fully local, no continuant order list.

    Source B,C is the donor, target A,L the receiver. BA+CL=D.
    Donor loses h degrees, recipient gains h degrees. The leading 1 of
    B' is implicit while its slot contains c. The inverse reads h and c
    from L' and the leading end of A' alone.
    """
    m = len(g)
    w = g.shape[1]
    if not m:
        return g
    x = np.vstack((unit(w), d, g)) if undo else np.vstack((d, g, unit(w)))
    sizes = np.zeros(w, Z) if undo else np.full(w, m, Z)
    for i in (range(m) if undo else range(m, 0, -1)):
        sel = np.flatnonzero(sizes == i)
        if not len(sel):
            continue
        a_len = m-i
        f = x[2*i+2+a_len:, sel] if undo else x[i+1:2*i+1, sel]
        for j0, piece in groups(degree(f)):
            assert j0 >= 0
            k = sel[piece]
            h = (a_len if undo else i)-j0
            r = i if undo else i-h
            a = m-r-h
            assert min(a, r) >= 0 and h > 0
            s = r+h
            stats[h] += len(k)
            if not undo:
                b = x[:s+1, k]
                source = x[s+1:s+2+r, k]
                A = x[2*s+1:2*s+a+2, k]
                L = x[2*s+a+2:, k]
                c = source[-1]
                ci = I[c]
                bp = np.vstack((M(source[:-1], ci), unit(len(k))))
                p, rem = divide_high(b, bp)
                cp = M(rem, c)
                ap = multiply_high(p, A, M(L, c))
                lp = M(A, ci) if a else ci[None, :]
                # The fresh leading coefficient of bp is a clean 1.
                # This expression uncomputes the temporary value c.
                clean = (M(ap[-1], I[lp[-1]]) if a else I[lp[-1]]) ^ c
                assert not clean.any()
                x[:, k] = np.vstack((bp, cp, ap, lp, blank(h-1, len(k))))
                sizes[k] = r
            else:
                bp = x[:r+1, k]
                cp = x[r+1:2*r+1, k]
                ap = x[2*r+1:2*r+a+h+2, k]
                lp = x[2*r+a+h+2:2*r+2*a+h+3, k]
                c = M(ap[-1], I[lp[-1]]) if a else I[lp[-1]]
                ci = I[c]
                A = M(lp, c) if a else unit(len(k))
                p, rem = divide_high(ap, A)
                L = M(rem, ci)
                b = multiply_high(p, bp, M(cp, ci))
                source = np.vstack((M(bp[:-1], c), c[None, :]))
                x[:, k] = np.vstack((b, source, blank(h-1, len(k)), A, L))
                sizes[k] = s
            # Monic bp never needs a product by its leading coefficient.
            # Inverse for the guard c is counted in both directions.
            # Count direct products, allowing only known unit coefficients.
            sc = 2*r+a+(a+1 if a else 0)+int(bool(a))
            tri = (r+a+int(bool(a)))*(h+1)
            event(cost, idx[k], 'reciprocal_mod_D', sc+tri,
                  2+int(undo and a != 0))
        if obs is not None:
            assert not undo and (sizes == i-1).all()
            obs.append(x[1:].astype(np.uint16) if i == 1 else x.astype(np.uint16))
    assert (sizes == (m if undo else 0)).all()
    if undo:
        assert (x[-1] == 1).all()
        equal(x[:m+1], d)
        return x[m+1:-1]
    assert (x[0] == 1).all()
    equal(x[1:m+2], d)
    return x[m+2:]


def twist(d, z, count, undo, cost, idx):
    """z <- z/Q^count mod d, or undo. d is a unit at Q."""
    m = len(z)
    if not m:
        return z
    if m == 1:
        root = M(d[0], I[d[1]])
        q = SQ(root) ^ root ^ K
        assert q.all()
        event(cost, idx, 'divide_Q', 1+count, 1+int(not undo))
        for _ in range(count):
            z = M(z, q if undo else I[q])
        return z
    if undo:
        # Invert the triangular top-two substitution, then restore Q heads.
        top = I[d[-1]]
        for _ in range(count):
            t = timesq(z)
            v = M(t[-1], top)
            u = M(t[-2] ^ M(v, d[-2]), top)
            z = t[:m].copy()
            z ^= M(d[:m], u)
            z[1:] ^= M(d[:m-1], v)
        event(cost, idx, 'divide_Q', (3+2*m-1)*count, 1)
    else:
        di = einv(qrem(d))
        for _ in range(count):
            h = emul(qrem(z), di)
            t = np.vstack((blank(1, z.shape[1]), prod(d[1:], h)))
            v = splitq(t)[2:]
            v[:m-2] ^= splitq(z)[2:]
            z = v
        event(cost, idx, 'divide_Q', 3+(3+2*m)*count, 1)
    return z


def terminal(z, undo=False, cost=None, obs=None):
    out = z.copy()
    stats = Counter()
    for h, ix in groups(first(z[:36])):
        assert h <= N and not z[36:36+h, ix].any()
        d, v = z[h:36, ix], z[36+h:, ix]
        if undo:
            v = twist(d, v, h+1, True, cost, ix)
            v = dual(d, v, True, cost, ix, stats)
        else:
            v = dual(d, v, False, cost, ix, stats, obs)
            v = twist(d, v, h+1, False, cost, ix)
        out[36+h:, ix] = v
    return out, stats





def second_jet(y, r, x0, f, back, cost, ids):
    """W/t^f <-> 1/(S_1/t^f), with one reciprocal for both steps."""
    k = 1+f
    event(cost, ids, 'pair', 3*(len(y)-1))
    if back:
        v = y.copy()
        v[1:] ^= emul(y[:-1], r)
        if k < len(v):
            v[k] ^= x0
        return reciprocal(v, cost, ids, esq(x0))
    u = reciprocal(y, cost, ids, esq(x0))
    if k < len(u):
        u[k] ^= x0
    for i in range(1, len(u)):
        u[i] ^= emul(u[i-1], r)
    return u


def pair_forward(s, cost, indices):
    """At most the current two digits exist, neither enters a pivot tape."""
    w = s.shape[2]
    for e, sel in groups(first((s != 0).any(axis=1))):
        if e == len(s):
            continue
        x = s[:, :, sel]
        if e:
            d, rem = digit(x, e, cost, indices[sel])
        else:
            t = x[0]
            a = einv(t)
            r = emul(t, conjugate(a))
            d = change(inverse_basis('digit', 2), a)
            rem = x[1:] ^ emul(x[:-1], r)
            event(cost, indices[sel], 'pair', 6+3*len(rem), 1)
        for f, sub in groups(first((rem != 0).any(axis=1))):
            ix = sel[sub]
            if f == len(rem):
                yield ix, d[:, sub], None, rem[:, :, sub]
                continue
            assert len(rem) >= 2*f+1
            if e:
                b, rest = digit(rem[:, :, sub], f, cost, indices[ix])
            else:
                u = second_jet(rem[f:, :, sub], r[:, sub], t[:, sub], f, False,
                               cost, indices[ix])
                l = f+1
                b = change(inverse_basis('digit', 2*l), u[:l].reshape(2*l, -1))
                rest = u[l:]
                k = min(l, len(rest))
                if k:
                    rest[:k] ^= conjugate(u[:l][::-1][:k])
            yield ix, d[:, sub], b, rest


def pair_inverse(d, b, y, cost, ids):
    e = len(d)//2-1
    if e:
        if b is not None:
            y = undigit(b, y, len(b)//2-1, cost, ids)
        return undigit(d, y, e, cost, ids)
    a = change(basis('digit', 2), d)
    t = einv(a)
    r = emul(t, conjugate(a))
    if b is not None:
        l = len(b)//2
        f = l-1
        db = change(basis('digit', 2*l), b).reshape(l, 2, -1)
        u = np.concatenate((db, y))
        k = min(l, len(y))
        if k:
            u[l:l+k] ^= conjugate(db[::-1][:k])
        z = second_jet(u, r, t, f, True, cost, ids)
        v = np.concatenate((np.zeros((f, 2, len(ids)), Z), z))
    else:
        assert not y.any()
        v = y
    event(cost, ids, 'pair', 6+3*len(v), 1)
    x = np.concatenate((t[None, :, :], v))
    for i in range(1, len(x)):
        x[i] ^= emul(x[i-1], r)
    return x


def lift(s, cost=None, obs=None):
    w = s.shape[1]
    y = np.vstack((unit(w), change(basis('input', 70), s)))
    used = np.zeros(w, Z)
    stats = Counter()
    ordinary = np.ones(w, bool)
    for m in range(0, N, 2):
        select = np.flatnonzero(used == m)
        if not len(select):
            continue
        series = y[2*m+1:, select].reshape(N-m, 2, -1)
        for sub, d, b, rest in pair_forward(series, cost, select):
            ix = select[sub]
            f, g = y[:m+1, ix], y[m+1:2*m+1, ix]
            for p in (d, b):
                if p is None:
                    continue
                h = len(p)-1
                stats[h] += len(ix)
                if h > 1:
                    ordinary[ix] = False
                f, g = push(f, g, p, cost, ix)
                used[ix] += h
            y[:, ix] = np.vstack((f, g, rest.reshape(2*len(rest), len(ix))))
        if obs is not None:
            assert (used == min(N, m+2)).all()
            obs.append(y.astype(np.uint16))
    out = blank(71, w)
    for m, ix in groups(used):
        assert not y[2*m+1:, ix].any() and y[m, ix].all() and y[0, ix].all()
        out[N-m:36, ix] = y[:m+1, ix]
        out[71-m:, ix] = y[m+1:2*m+1, ix]
    return out, stats, ordinary & (used == N)


def unlift(z, cost=None):
    w = z.shape[1]
    m0 = N-first(z[:36])
    assert (m0 >= 0).all()
    y = blank(71, w)
    for m, ix in groups(m0):
        assert not z[36:71-m, ix].any()
        y[:m+1, ix] = z[N-m:36, ix]
        y[m+1:2*m+1, ix] = z[71-m:, ix]
    stats = Counter()
    for m in range(N, 0, -1):
        ids = np.flatnonzero(m0 == m)
        if not len(ids):
            continue
        grid = change(basis('grid', m), y[m+1:2*m+1, ids])
        for e, ii in groups(first(grid)//2):
            ix = ids[ii]
            f, g, b = pop(y[:m+1, ix], y[m+1:2*m+1, ix], e, cost, ix)
            stats[len(b)-1] += len(ix)
            if m % 2:
                todo = [(None, np.arange(len(ix)))]
            else:
                c = change(basis('grid', len(g)), g)
                todo = groups(first(c)//2)
            for e1, sub in todo:
                kk = ix[sub]
                if e1 is None:
                    F, G, d, digit2 = f[:, sub], g[:, sub], b[:, sub], None
                else:
                    F, G, d = pop(f[:, sub], g[:, sub], e1, cost, kk)
                    digit2 = b[:, sub]
                    stats[len(d)-1] += len(kk)
                tail = y[2*m+1:, kk].reshape(N-m, 2, len(kk))
                s = pair_inverse(d, digit2, tail, cost, kk)
                m0[kk] = len(G)
                y[:, kk] = np.vstack((F, G, s.reshape(2*len(s), len(kk))))
    assert not m0.any() and (y[0] == 1).all()
    return change(inverse_basis('input', 70), y[1:]), stats


def old_schedule(y):
    # Independent diagnostic only. At infinity, the ordinary Euclidean
    # gaps of D/P are precisely the lengths of the paired moment jumps.
    out = Counter()
    jobs = [(y[h:36, ix], y[36+h:, ix]) for h, ix in groups(first(y[:36])) if h < N]
    while jobs:
        b, c = jobs.pop()
        for r, ix in groups(degree(c)):
            assert r >= 0
            out[len(b)-1-r] += len(ix)
            if r:
                v = c[:r+1, ix]
                jobs.append((v, divide_high(b[:, ix], v)[1]))
    return out


def synthetic():
    # Promised distinct nonzero support. No intermediate state is supplied.
    # A=Q^e mod D forces an initial jump 2e+1; the dual prescription
    # G proportional to Q^e forces the corresponding final jump.
    specs = []
    for m in range(1, N+1):
        for e in range((m+1)//2):
            specs.append((m, e, 0))
            specs.append((m, e, 1))
    w = len(specs)
    s = blank(70, w)
    dp = blank(71, w)
    for m, ix in groups(np.array([a[0] for a in specs], Z)):
        alpha = np.arange(1, m+1, dtype=Z)[:, None]
        d = unit(1)
        for t in alpha:
            d = prod(d, np.stack((t, np.ones_like(t))))
        p = blank(m, len(ix))
        poles = np.array([N-specs[i][1] if not specs[i][2]
                          else N-m+1+specs[i][1] for i in ix], Z)
        for k, t in enumerate(alpha):
            den = np.ones(1, Z)
            for i, u in enumerate(alpha):
                if i != k:
                    den = M(den, t ^ u)
            qp = SQ(t) ^ t ^ K
            powers = np.ones(N+1, Z)
            for i in range(N):
                powers[i+1] = M(powers[i:i+1], qp)[0]
            vals = I[M(den, powers[poles])]
            row = vals.copy()
            for j0 in range(70):
                s[j0, ix] ^= row
                row = M(row, t)
            q, r = divide_high(d, np.stack((t, np.ones_like(t))))
            assert not r.any()
            p ^= M(q, vals)
        dp[35-m:36, ix] = d
        dp[71-m:, ix] = p
    st, runs, _ = lift(s)
    dp1, gaps = terminal(st)
    equal(dp1, M(dp, dp1[35]))
    restored, gaps2 = terminal(dp1, True)
    equal(st, restored)
    z, runs2 = unlift(restored)
    equal(z, s)
    assert runs == runs2 and gaps == gaps2
    jet = change(basis('input', 70), s).reshape(N, 2, w)
    head = first((jet != 0).any(axis=1))
    tail = np.zeros(w, Z)
    for pad, ix in groups(first(st[:36])):
        tail[ix] = first(change(basis('grid', N-pad), st[36+pad:, ix]))//2
    for i, (m, e, which) in enumerate(specs):
        assert (head[i] if not which else tail[i]) == e
    assert set(runs) == set(range(1, 36, 2))
    return dict(rows=w, q_jumps=histogram(runs), euclid_gaps=histogram(gaps),
                prescribed_first=len(specs)//2, prescribed_last=len(specs)//2,
                support_1_to_35=True, failed=0, sha256=sha(s))


def sha(a):
    return hashlib.sha256(j.canonical_bytes(a)).hexdigest()


def histogram(c):
    return {str(k): int(c[k]) for k in sorted(c)}




def bit_columns(x):
    # A vector in the binary column space is packed across real observations.
    a = np.ascontiguousarray(x, dtype='<u2').view(np.uint8)
    b = np.unpackbits(a.reshape(len(x), -1, 2), axis=-1, bitorder='little')
    p = np.packbits(b[:, :, :12].transpose(0, 2, 1), axis=-1, bitorder='little')
    return [int.from_bytes(v, 'little') for v in p.reshape(-1, p.shape[-1])]


def extend(space, data):
    for v in data:
        while v:
            h = v.bit_length()
            if h not in space:
                space[h] = v
                break
            v ^= space[h]


def rank_certificate(states, paths):
    # Each edge is a WHOLE transition, including every coefficient of
    # both real polynomials, residual, tail scales and all moving slots.
    n = states[0].shape[1]
    cols = [bit_columns(x) for x in states]
    ranks = []
    spaces = []
    for q in cols:
        basis0 = {n: (1 << n)-1}
        extend(basis0, q)
        ranks.append(len(basis0))
        spaces.append(basis0)
    ranks_both = {}
    out = {}
    for key, path in paths.items():
        steps = []
        for i, t in zip(path, path[1:]):
            if (i, t) not in ranks_both:
                tmp = spaces[i].copy()
                extend(tmp, cols[t])
                ranks_both[i, t] = len(tmp)
            both = ranks_both[i, t]
            bits1 = both-ranks[i]
            bits2 = both-ranks[t]
            steps.append([i, t, both, bits1, bits2, (bits1+11)//12, (bits2+11)//12])
        left = sum(t[-2] for t in steps)
        right = sum(t[-1] for t in steps)
        out[key] = dict(forward=left, inverse=right, both=left+right, steps=steps)
    return dict(observations=n, ranks_with_constant=ranks,
                fields=['before', 'after', 'joint_rank', 'forward_bits', 'inverse_bits',
                        'forward_words', 'inverse_words'], paths=out)


def profile(cost):
    return {k: list(map(int, v[0])) for k, v in cost.items()}


def investigate(s, indices):
    z = [np.vstack((unit(len(indices)), s)).astype(np.uint16)]
    two = []
    one_f, one_b = tally(len(indices)), tally(len(indices))
    two_f, two_b = tally(len(indices)), tally(len(indices))
    state, steps, full = one_lift(s, one_f, z)
    assert full.all() and steps == {1: N*len(indices)}
    fast, steps_fast, good = lift(s, two_f, two)
    assert good.all() and steps_fast == steps
    equal(state, fast)
    for i, a in enumerate(two):
        equal(z[min(N, 2*i+2)], a)
    y1, stats = terminal(fast, False, two_f, z)
    z.append(y1.astype(np.uint16))
    y2, stats2 = terminal(y1, True, two_b)
    equal(y2, state)
    assert stats == stats2
    for algo, c in ((unlift, two_b), (one_unlift, one_b)):
        recovered, pops = algo(y2, c)
        equal(recovered, s)
        assert pops == steps
    assert len(z) == 72
    cert = rank_certificate(z, {
        'separate_to_G': list(range(36)),
        'paired_to_G': list(range(0, 36, 2))+[35],
        'four_to_G': list(range(0, 36, 4))+[35],
        'G_to_P_collapsed': [35, 71],
        'G_to_P_local': list(range(35, 72)),
        'G_to_P_pairs': list(range(35, 72, 2)),
        'G_to_P_four': list(range(35, 72, 4))})
    cert.update(indices_u32le_sha256=hashlib.sha256(np.asarray(indices, '<u4').tobytes()).hexdigest(),
                raw_sha256=sha(s), first_weighted_id=int(indices[0]),
                last_weighted_id=int(indices[-1]), trigger='35 simple Q steps and 35 simple degree drops in dual, from input alone')
    for key in ('reciprocal_mod_D', 'divide_Q'):
        one_f[key] = two_f[key]
        one_b[key] = two_b[key]
    prices = {tag: profile(v) for tag, v in
              [('separate_forward', one_f), ('separate_inverse', one_b),
               ('paired_forward', two_f), ('paired_inverse', two_b)]}
    return cert, prices


def process(name, moments, rows, powers, start, n):
    src = moments[j.COHORTS[name]]
    assert len(src) == n
    selected = []
    hashes = {k: hashlib.sha256() for k in (
        'input', 'restored', 'DG', 'output', 'monic_DP', 'oracle_DP')}
    weight, gaps, fixed_jumps, original = [Counter() for _ in range(4)]
    same = 0
    totals = {k: Counter() for k in ('forward', 'inverse')}
    for lo in range(0, n, 4096):
        hi = min(n, lo+4096)
        sample = src[lo:hi, :70].T.astype(Z)
        left, right = tally(hi-lo), tally(hi-lo)
        dg, steps, full = lift(sample, left)
        result, degrees = terminal(dg, False, left)
        back, reverse_degrees = terminal(result, True, right)
        equal(back, dg)
        recovered, pops = unlift(back, right)
        equal(recovered, sample)
        assert steps == pops and degrees == reverse_degrees
        # The independent tables are opened here as comparators only.
        at = slice(start+lo, start+hi)
        expected = np.hstack((rows[at, :36], powers[at])).T.astype(Z)
        assert result[35].all() and expected[35].all()
        equal(M(result, expected[35]), M(expected, result[35]))
        monic = M(result, I[result[35]])
        same += int((result[35] == expected[35]).sum())
        weight.update(map(int, N-first(result[:36])))
        fixed_jumps.update(steps)
        gaps.update(degrees)
        original.update(old_schedule(result))
        for name2, c in (('forward', left), ('inverse', right)):
            for kind, v in c.items():
                totals[name2][kind+'_M'] += int(v[:, 0].sum())
                totals[name2][kind+'_I'] += int(v[:, 1].sum())
        if name == 'weighted':
            # 35 simple divisions iff exactly 70 scalar inversions forward.
            eligible = full & (left['reciprocal_mod_D'][:, 1] == 70)
            selected.extend(map(int, lo+np.flatnonzero(eligible)))
        else:
            t, u, _ = one_lift(sample)
            equal(dg, t)
            assert steps == u
            recovered0, u = one_unlift(dg)
            equal(recovered0, sample)
            assert steps == u
        for dig, a in zip(hashes.values(), (sample, recovered, dg, result, monic, expected)):
            dig.update(j.canonical_bytes(a))
    assert hashes['input'].digest() == hashes['restored'].digest()
    extent = sum(k*v for k, v in weight.items())
    assert all(sum(k*v for k, v in c.items()) == extent for c in (gaps, fixed_jumps, original))
    if name == 'directed':
        assert set(original) == set(range(1, 36))
    if name == 'weighted':
        assert original[2] == 731 and max(original) == 2
    print(name, n, 'Q steps', dict(fixed_jumps), 'same gauge', same, flush=True)
    return dict(rows=n, support=histogram(weight), schur_Q_jumps=histogram(fixed_jumps),
                dual_gaps=histogram(gaps), original_infinity_gaps=histogram(original),
                same_scale=same, changed_scale=n-same, wrong_projective_pairs=0,
                different_restored_moments=0, different_restored_DG=0,
                hashes={k: v.hexdigest() for k, v in hashes.items()},
                dynamic_word_operations={k: dict(v) for k, v in totals.items()}), selected


def main():
    u, tr = K, 0
    for _ in range(12):
        tr ^= u
        u = int(SQ(np.array([u], Z))[0])
    assert tr == 1
    equal(change(basis('input', 70), inverse_basis('input', 70)), np.eye(70, dtype=Z))
    extra = synthetic()
    print('synthetic', extra['rows'], 'all odd jumps', flush=True)
    moments = j.data6()
    rows, powers = j.dw.data()
    assert not any(a.flags.writeable for a in (moments, rows, powers))
    assert rows.shape == (103078, 106) and powers.shape == (103078, 35)
    start, cohorts = 0, {}
    for name, n in (('historical', 14), ('directed', 664), ('weighted', 102400)):
        cohorts[name], selected = process(name, moments, rows, powers, start, n)
        start += n
    assert len(selected) >= 1856
    ids = selected[:1856]
    sample = moments[j.COHORTS['weighted']][ids, :70].T.astype(Z)
    cert, prices = investigate(sample, ids)
    print('prices', prices, flush=True)
    print('ranks', {k: v['both'] for k, v in cert['paths'].items()}, flush=True)
    vs = dict(license='Apache-2.0', scope='Fixed public DQI over GF(4096), word arithmetic only',
              input='70 original Laurent coefficients', degree_two_place=[K, 1, 1],
              absolute_trace=tr, public_jet_matrix_rank=70,
              rows=103078, cohorts=cohorts, synthetic=extra,
              rank_certificate=cert, rank_eligible=len(selected),
              first_regular_weighted_word_prices_M_I=prices,
              all_projective_pairs_match=True, all_returns_match=True,
              quotient_tape=False, gate_check=False)
    ranks = {k: v['both'] for k, v in cert['paths'].items()}
    proj = dict(build=False, new_score=None, net_saving=None, exact_Q=None,
                exact_T=None, target_T_strict=132794, target_Q_max=889,
                model='Only for isolated transitions, nonlinear primitives producing <=12 new binary dimensions at >=42 T each. No retained nonlinear work between transitions.',
                separate_to_G_only_T=42*ranks['separate_to_G'],
                paired_to_G_only_T=42*ranks['paired_to_G'],
                paired_with_local_dual_T=42*(ranks['paired_to_G']+ranks['G_to_P_local']),
                paired_with_paired_dual_T=42*(ranks['paired_to_G']+ranks['G_to_P_pairs']),
                paired_with_four_dual_T=42*(ranks['paired_to_G']+ranks['G_to_P_four']),
                four_with_four_dual_T=42*(ranks['four_to_G']+ranks['G_to_P_four']),
                paired_with_one_dual_T=42*(ranks['paired_to_G']+ranks['G_to_P_collapsed']),
                boundary_words=71, dual_uncompressed_words=72,
                missing=['coherent controls and variable-length routing', 'in-place field gates and workspace',
                         'sign payments and cleanup', 'full physical peak and integration'],
                next_test='Merge four place steps and four reciprocal steps. Check fresh rank and reversible implementation with no retained normalizing scalar.')
    receipt = {'VERIFIED': vs, 'PROJECTED': proj}
    handoff = dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
                   method='Conjugate jets, paired Schur reduction, normalized reciprocal transfer',
                   verified='Moments -> common-scale D*,P* -> original moments on words',
                   rows=103078, synthetic=extra['rows'], target_achieved=False,
                   prices_M_I=prices, exact_Q=None, exact_T=None,
                   weighted=cohorts['weighted']['hashes'], projected=proj,
                   runner=r'python -I -B ..\guard.py check.py')
    for path, obj in (('receipt.json', receipt), ('handoff.json', handoff)):
        Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)
                              + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()

