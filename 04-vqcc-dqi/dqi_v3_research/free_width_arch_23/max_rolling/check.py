# SPDX-License-Identifier: Apache-2.0
r"""Adjacent q projections on the strict F,G port. Fixed Google VQCC DQI only.
From max_rolling, with the CPU prefix: python -I -B ..\guard.py check.py
"""
from pathlib import Path
from collections import Counter
import importlib.util
import sys
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / 'free_width_arch_11' / 'chair'))
import fold as j
sys.path.insert(0, str(LAB / 'free_width_arch_12' / 'chair'))
import digit as gates


def local(name, file):
    spec = importlib.util.spec_from_file_location(name, LAB/file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pt = local('rolling_pt', 'free_width_arch_11/max_pair24/check.py')
m = local('rolling_field', 'free_width_arch_14/max_foldjet/check.py')
N = 35
K = 2048
Z = np.int32
zero, same, mul, sq, inv = m.zero, m.equal, j.mul, j.sq, j.I
ex, inv2, sq2, kap = m.times, m.reciprocal, m.square, m.kap
odd_ref = LAB/'free_width_arch_13'/'receipts'/'odd.json'


def sha(x):
    return hashlib.sha256(j.canonical_bytes(x)).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def groups(keys):
    if (keys == keys[0]).all():
        yield int(keys[0]), slice(None)
    else:
        yield from m.partition(keys)


def degree(x):
    assert x.any(0).all()
    return len(x)-1-(x[::-1] != 0).argmax(0)


def pad(x, n):
    if len(x) >= n:
        return x[:n]
    return np.vstack((x, zero(n-len(x), x.shape[1])))


def basis():
    # The moment transform in R13/placed, using only fixed linear maps.
    q = np.ones(1, Z)
    for _ in range(N):
        q = np.pad(q, (2, 0)) ^ np.pad(q, (1, 1)) ^ np.pad(kap[q], (0, 2))
    t = zero(70, 70)
    for a in range(70):
        t[a, :70-a] = q[a+1:]
    u = m.by_q(t)
    v = m.gauss(u)
    same(m.linear(u, v), np.eye(70, dtype=Z))
    return u, v


def X(a):
    # Multiplication by X in slots [1, X, q, Xq, ...]. X² = q + X + K.
    b = zero(1+len(a), a.shape[1])
    b[1:] = a
    b[1:len(a):2] ^= a[1::2]
    b[:2*(len(a)//2):2] ^= kap[a[1::2]]
    return b


def poly(a, b, size=None):
    if size is None:
        size = len(a)+len(b)-1
    val = zero(size, a.shape[1])
    if len(a) < len(b):
        a, b = b, a
    xa = X(a)
    for r in range(min(size, len(b))):
        off = r & ~1
        src = xa if r & 1 else a
        w = min(size-off, len(src))
        val[off:off+w] ^= mul(src[:w], b[r])
    return val


def series_div(a, b, n):
    """Polynomial division by a q unit to 2*n slots, only for local blocks."""
    if n == 1:
        return ex(a[:2], inv2(pad(b, 2)))
    f = inv2(pad(b, 2))
    y = pad(a, 2*n).copy()
    bx = X(b)
    for k in range(0, 2*n, 2):
        u, v = ex(f, y[k:k+2])
        for p, q in ((u, b), (v, bx)):
            width = min(len(q), 2*n-k)
            if width > 2:
                y[k+2:k+width] ^= mul(p, q[2:width])
        y[k] = u
        y[k+1] = v
    return y


def one(n):
    w = zero(2, n)
    w[0] = 1
    return w


def parse(a):
    # The two original q digits mapped to value and formal derivative at theta.
    b = pad(a, 4)
    d = b[2:4].copy()
    d[0] ^= b[1]
    return b[:2], d


def output(x, y):
    z = np.vstack((x, y))
    z[2] ^= z[1]
    return z


def dual_product(a, b):
    x, u = parse(a)
    y, v = parse(b)
    return ex(x, y), ex(x, v) ^ ex(u, y)


def dual_recip(a, b):
    z, t = dual_product(a, b)
    r = inv2(z)
    return output(r, ex(t, sq2(r)))


def two_shear(x, a, b):
    z, t = dual_product(a, b)
    # x1 (in the derivative coordinates) is a dirty target. The two
    # shears differ by z'/(z^2). No register for that digit is needed.
    x[2] ^= x[1]
    x[2:] ^= ex(t, sq2(x[:2]))
    x[:2] ^= inv2(z)
    x[2:] ^= ex(t, sq2(x[:2]))
    x[2] ^= x[1]


def add_edge(x, a, b):
    if len(x) == 2:
        x ^= inv2(ex(pad(a, 2), pad(b, 2)))
    elif len(x) == 4:
        two_shear(x, a, b)
    else:
        # Exceptional blocks only: no vector of inverse digits. Conjugate
        # the constant translation by y_+ <- (y + a*b*y²)_+.
        general_edge(x, a, b)


def general_edge(x, a, b, from_zero=False):
    # Classical grouping of the polynomial products; all z slots are
    # read-only forms of a,b and can be streamed in the scalar formula.
    # y_j += [q^j] z*y^2 reads only y_0 .. y_floor(j/2), for j>0.
    z = poly(a, b, len(x))
    n = len(x)//2
    if from_zero:
        x[:2] = inv2(z[:2])
    for backwards in ((True,) if from_zero else (False, True)):
        for k in (range(1, n) if backwards else range(n-1, 0, -1)):
            # [q^k] z * sum_j q^(2j) ( (u_j+v_j X)^2 mod q + q*v_j² )
            t = np.arange(k//2+1)
            w = x.reshape(n, 2, -1)[t]
            s = sq2(w)
            j0 = k-2*t
            grid = z.reshape(n, 2, -1)
            val = np.bitwise_xor.reduce(ex(grid[j0], s), axis=0)
            use = j0 > 0
            d = grid[j0[use]-1]
            val ^= np.bitwise_xor.reduce(mul(s[use, 1:2], m.rev(d)), axis=0)
            x[2*k:2*k+2] ^= val
        if not backwards:
            x[:2] ^= inv2(z[:2])


def reduce_inplace(a, b, back=False):
    """a -> remainder || quotient. Quotient also uses [1,X,q,Xq,...]."""
    d = len(b)-1
    assert b[-1].all() and len(a) > d
    r = len(a)-d
    lead = b[-1] if back else inv[b[-1]]
    bx = X(b)
    for k in (range(r) if back else range(r-1, -1, -1)):
        lo = k & ~1
        high = k+d
        src = bx if k & 1 else b
        if not back:
            a[high] = mul(a[high], lead)
        a[lo:high] ^= mul(a[high], src[:-1])
        if back:
            a[high] = mul(a[high], lead)


def multiply_chart(x, z, back):
    # Diagonal z_0, off-diagonal q-grid convolution, with only previous
    # input slots needed. For the inverse visit them from left to right.
    n = len(x)
    v = inv2(z[:2]) if back else z[:2]
    zx = X(z)
    for k in (range(0, n, 2) if back else range(n-2, -1, -2)):
        if not back:
            x[k:k+2] = ex(v, x[k:k+2])
        for a in range(0, k, 2):
            x[k:k+2] ^= mul(z[k-a:k-a+2], x[a]) ^ mul(zx[k-a:k-a+2], x[a+1])
        if back:
            x[k:k+2] = ex(v, x[k:k+2])


def bridge(x, b, c, v):
    # b is a nonunit, a=c+vb, so the two missing edges sum to v/(a*c).
    # All entries of z are recomputable from the packed operands.
    a = pad(c, len(x)) ^ poly(v, b, len(x))
    z = poly(a, c, len(x))
    multiply_chart(x, z, False)
    x ^= pad(v, len(x))
    multiply_chart(x, z, True)



class Batch:
    """Host vectorisation only. XOR translations at different depths commute.
    Capture truncated operands *before* overwriting the dividend, then apply
    them to independent zero windows and accumulate on the correct lanes.
    A literal pass visits each edge on the current target in order.
    """
    def __init__(self, x):
        self.x = zero(*x.shape)
        width = len(x)
        cap = min(16384, 131072//width)
        self.a, self.b = zero(width, cap), zero(width, cap)
        self.ids = zero(cap)
        self.pos = 0

    def send(self, a, b, ids):
        start = 0
        while start < len(ids):
            w = min(len(ids)-start, len(self.ids)-self.pos)
            new = slice(self.pos, self.pos+w)
            old = slice(start, start+w)
            for data, src in ((self.a, a), (self.b, b)):
                size = min(len(data), len(src))
                data[:size, new] = src[:size, old]
                data[size:, new] = 0
            self.ids[new] = ids[old]
            start += w
            self.pos += w
            if self.pos == len(self.ids):
                self.flush()

    def flush(self):
        if not self.pos:
            return
        a, b = self.a[:, :self.pos], self.b[:, :self.pos]
        if len(a) == 2:
            delta = inv2(ex(a, b))
        elif len(a) == 4:
            delta = dual_recip(a, b)
        else:
            delta = zero(*a.shape)
            general_edge(delta, a, b, from_zero=True)
        for out, row in zip(self.x, delta, strict=True):
            np.bitwise_xor.at(out, self.ids[:self.pos], row)
        self.pos = 0


BATCH = True

def walk(a, b, x, stats, queue, ids):
    """Inside a packed Euclidean pass. All quotient words are on the
    dividend. Host array slices and recursion implement the degree cases.
    """
    for d, sel in groups(degree(b)):
        assert d >= 0
        left = a[:, sel]
        right = b[:d+1, sel]
        y = x[:, sel]
        count = y.shape[1]
        on = pad(left, 2).any(0)
        live = pad(right, 2).any(0)
        assert np.all(on | live)
        regular = live & on
        if queue is not None:
            if regular.all():
                queue.send(left, right, ids[sel])
            elif regular.any():
                queue.send(left[:, regular], right[:, regular], ids[sel][regular])
        elif regular.all():
            add_edge(y, left, right)
        elif regular.any():
            u = y[:, regular]
            add_edge(u, left[:, regular], right[:, regular])
            y[:, regular] = u
        stats['edges'] += int(regular.sum())
        stats['deficient_steps'] += count*int(d != len(b)-1)
        if d:
            reduce_inplace(left, right)
            if not live.all():
                hit = ~live
                u = y[:, hit]
                bridge(u, right[:, hit], left[:d, hit], left[d:, hit])
                y[:, hit] = u
                stats['bridges'] += int(hit.sum())
            walk(right, left[:d], y, stats, queue, ids[sel])
            reduce_inplace(left, right, True)
        if not isinstance(sel, slice):
            x[:, sel] = y
            same(left, a[:, sel])
            same(right, b[:d+1, sel])


def project(f, g, x, stats):
    """XOR W=Q/F into an existing window. Inputs are never degree-normalized.

    The first 2 low quotient words t in qG=tF+r can be dropped, since
    t mod q = (r mod q)/(F mod q). All later quotients replace high words.
    """
    i = len(g)
    assert len(f) == i+1 and f[:2].any(0).all() and len(x) % 2 == 0
    if not i:
        return
    stats['calls'] += x.shape[1]
    stats['precision_'+str(len(x)//2)] += x.shape[1]
    for n, s in groups(degree(f)):
        w = x[:, s]
        if n < i:
            stats['degree_loss'] += w.shape[1]
        if not n:
            stats['constant_F'] += w.shape[1]
            continue
        a, b = f[:n+1, s], g[:, s]
        # At entry two temporary words are zero. Clear their information
        # after reduction and use the 2i+1 data slots for all inner divisions.
        p = np.vstack((zero(2, w.shape[1]), b))
        reduce_inplace(p, a)
        r = p[:n]
        p[n:n+2] ^= ex(pad(r, 2), inv2(a[:2]))
        assert not p[n:n+2].any()
        queue = Batch(w) if BATCH else None
        walk(a, r, w, stats, queue, np.arange(w.shape[1], dtype=Z))
        if queue is not None:
            queue.flush()
            w ^= queue.x
        p[n:n+2] ^= ex(pad(r, 2), inv2(a[:2]))
        reduce_inplace(p, a, True)
        assert not p[:2].any()
        same(p[2:], b)
        if not isinstance(s, slice):
            x[:, s] = w


def adj(x0, f, u):
    # [q^1] 1/(f*u), given x0=1/(f*u) mod q.
    _, t = dual_product(f, u)
    y = ex(t, sq2(x0))
    y[0] ^= x0[1]
    return y


def expand(f, g, d, e):
    h = 2*e+1
    u = poly(f, d)
    u[2*e+2:] ^= g
    v = zero(len(g)+h, f.shape[1])
    v[2*e:2*e+len(f)] = f
    assert u[:2].any(0).all()
    return u, v


def peel(u, v, e):
    # No d, prior state, or forward degree flags enter here.
    j0 = 2*e
    f = v[j0:].copy()
    assert f[:2].any(0).all()
    d = series_div(u, f, e+1)
    g = u ^ poly(f, d)
    assert not g[:j0+2].any()
    return f, g[j0+2:], d


def step_value(f, y, e):
    # d and the shifted y can be exchanged by the same involution.
    n = 2*e+2
    if e == 0:
        return inv2(ex(sq2(pad(f, 2)), y))
    q = poly(f, f, n)
    return series_div(pad(one(y.shape[1]), n), poly(q, y, n), e+1)


def order(y):
    d = (y[::2] | y[1::2]) != 0
    return np.where(d.any(0), d.argmax(0), len(y)//2)


def store(pair, ids, u, v):
    a, b = pair
    a[:len(u), ids] = u
    b[:len(v), ids] = v


def finish_pair(f, g):
    # A homogeneous number of padding clocks, see R16/chair/DERIVATION.
    for _ in range(N-len(g)):
        f, g = np.vstack((zero(2, f.shape[1]), g)), f
    return f, g


def forward(raw, stats):
    """At an even cut the tail is raw. At an odd cut its first slot
    already contains h_i + W_i, by the previous sliding displacement.
    """
    n = raw.shape[1]
    tail = raw.copy()
    # Full-size backing arrays in the numerical checker. In the word layout
    # only sizes i+1, i, 70-2i are live at cut i. Audit outputs never feed back.
    U, V = zero(36, n), zero(35, n)
    U[0] = 1
    pos = zero(n)
    tape = zero(70, n)
    for i in range(N):
        ids = np.flatnonzero(pos == i)
        if not len(ids):
            continue
        m0 = N-i
        r = min(2-i % 2, m0)
        y = tail[2*i:, ids]
        f, g = U[:i+1, ids], V[:i, ids]
        if i % 2 == 0:
            project(f, g, y[:2*r], stats)
        reg = y[:2].any(0)
        if reg.any():
            lane = ids[reg]
            a, b = f[:, reg], g[:, reg]
            y0 = y[:2, reg]
            d = step_value(a, y0, 0)
            u, v = expand(a, b, d, 0)
            if r == 2:
                tail[2*i+2:2*i+4, lane] = y[2:4, reg] ^ adj(y0, a, u)
                stats['sliding'] += len(lane)
            store((U, V), lane, u, v)
            tape[2*i:2*i+2, lane] = d
            pos[lane] += 1
            stats['span_1'] += len(lane)
        if reg.all():
            continue
        ids = ids[~reg]
        a, b, z = f[:, ~reg], g[:, ~reg], y[:, ~reg]
        if r < m0:
            # Release the trial window, then use the remaining tail itself.
            project(a, b, z[:2*r], stats)
            project(a, b, z, stats)
        for e, sel in groups(order(z)):
            assert e > 0
            lane = ids[sel]
            f0, g0, t = a[:, sel], b[:, sel], z[:, sel]
            if e == m0:
                assert not t.any()
                u, v = finish_pair(f0, g0)
                store((U, V), lane, u, v)
                stats['stops'] += len(lane)
                continue
            h = 2*e+1
            assert h <= m0
            d = step_value(f0, t[2*e:2*h], e)
            u, v = expand(f0, g0, d, e)
            tape[2*(i+e):2*(i+h), lane] = d
            if h < m0:
                # Restore the untouched future. Reapply just the consumed
                # window to put the prefix back in canonical biased form.
                project(f0, g0, t, stats)
                project(f0, g0, t[:2*h], stats)
                same(step_value(f0, d, e), t[2*e:2*h])
                if (i+h) % 2:
                    project(u, v, t[2*h:2*h+2], stats)
                tail[2*(i+h):, lane] = t[2*h:]
            store((U, V), lane, u, v)
            pos[lane] += h
            stats['span_'+str(h)] += len(lane)
    return U, V, tape, pos


def val(a):
    s = a != 0
    return np.where(s.any(0), s.argmax(0)//2, 100)


def backward(X0, X1, stats):
    """Only the padded pair. Recover every h and block in reverse."""
    U, V = X0.copy(), X1.copy()
    n = U.shape[1]
    x, y = val(U), val(V)
    padlen = 2*np.minimum(x, y)+(x > y)
    assert (padlen <= N).all()
    pos = N-padlen
    size = pos.copy()
    tail, tape = zero(70, n), zero(70, n)
    for h, sub in groups(padlen):
        if not h:
            continue
        i = N-h
        a, b = (V, U) if h & 1 else (U, V)
        f = a[h & ~1:, sub].copy()
        g = b[h+(h & 1):, sub].copy()
        assert len(f) == i+1 and len(g) == i
        z = tail[2*i:, sub]
        project(f, g, z, stats)
        if i & 1:
            project(f, g, z[:2], stats)
        if not isinstance(sub, slice):
            tail[2*i:, sub] = z
        store((U, V), sub, f, g)
        stats['stops'] += z.shape[1]
    for k in range(N, 0, -1):
        ids = np.flatnonzero(pos == k)
        if not len(ids):
            continue
        for e, sub in groups(val(V[:k, ids])):
            h = 2*e+1
            i = k-h
            assert i >= 0
            lane = ids[sub]
            u, v = U[:k+1, lane], V[:k, lane]
            f, g, d = peel(u, v, e)
            tape[2*(i+e):2*k, lane] = d
            z = tail[2*i:, lane]
            z[2*e:2*h] = step_value(f, d, e)
            if e:
                if k & 1 and k < N:
                    project(u, v, z[2*h:2*h+2], stats)
                project(f, g, z[:2*h], stats)
                if i & 1:
                    project(f, g, z[:2], stats)
            elif not i & 1:
                if k < N:
                    z[2:4] ^= adj(z[:2], f, u)
                    stats['sliding'] += len(lane)
                project(f, g, z[:min(4, len(z))], stats)
            tail[2*i:, lane] = z
            store((U, V), lane, f, g)
            pos[lane] = i
            stats['span_'+str(h)] += len(lane)
    assert not pos.any() and (U[0] == 1).all()
    return tail, tape, size


def norm_pair(s, a, b, erase=None):
    p, q = pt.norm(s, a), pt.norm(s, b)
    if erase is None:
        r = s.alloc(12)
        j.xorprod(s, p, q, r)
    else:
        r = s.hmr(erase)
        pt.payprod(s, p, q, r)
        s.settle(r)
    pt.norm(s, a, p)
    pt.norm(s, b, q)
    return r


def conj_piece(s, a, b, dest, first):
    # Write one coefficient of conjugate(a*b) to dest, or close its signs.
    def product(l, r):
        if dest is None:
            j.xorprod(s, l, r, w)
        else:
            pt.payprod(s, l, r, w)
    w = s.alloc(12) if dest is None else s.hmr(dest)
    pt.add(s, a[1], a[0])
    pt.add(s, b[1], b[0])
    product(a[0], b[0])
    pt.add(s, b[1], b[0])
    pt.add(s, a[1], a[0])
    if first:
        z, drop = j.hold(s, [b[1]], [K])
        product(a[1], z)
        drop()
    else:
        product(a[0], b[0])
    if dest is not None:
        s.settle(w)
    return w


def translate(s, a, b, x):
    # Store only one coordinate of bar(a*b) alongside N and 1/N.
    n = norm_pair(s, a, b)
    p = j.make(s, n, False)
    for k in range(2):
        t = conj_piece(s, a, b, None, k == 0)
        j.xorprod(s, p, t, x[k])
        conj_piece(s, a, b, t, k == 0)
    j.clear(s, n, p, False)
    norm_pair(s, a, b, n)


def whole(x):
    return sum(x, [])


def hi_divide(s, a, b, omit, back=False):
    """Degree d+1 dividend, d divisor, without the low omit dividend cells."""
    d = len(b)-1
    assert len(a) == d+2-omit and d >= omit
    u, v = a[-2:]
    def xtap(k, dest):
        src, constants = [], []
        if k:
            src.append(b[k-1])
            constants.append(1)
        if k & 1:
            src.append(b[k])
            constants.append(1)
        elif k < d:
            src.append(b[k+1])
            constants.append(K)
        t, drop = j.hold(s, src, constants)
        j.xorprod(s, v, t, dest)
        drop()
    def head():
        w = j.make(s, b[-1], False)
        j.scale(s, b[-1], w, u if back else v, not back)
        xtap(d, u)
        j.scale(s, b[-1], w, v if back else u, not back)
        j.clear(s, b[-1], w, False)
    if not back:
        head()
    for k in range(omit, d):
        j.xorprod(s, u, b[k], a[k-omit])
        xtap(k, a[k-omit])
    if back:
        head()


def quotient_low(s, f, x, back):
    # t -> t*F mod q on entry to the inner loop. No separate registers.
    signs = gates.mul_digit(s, f, x, back)
    pt.narrow(s, f, [(x, (signs[:12], signs[12:]), not back, back)], False)


def translate_last(s, a, b, x):
    # b has one word and a has two words. N(a)b is a scalar.
    def denominator(erase=None):
        na = pt.norm(s, a)
        if erase is None:
            v = s.alloc(12)
            j.xorprod(s, na, b[0], v)
        else:
            v = s.hmr(erase)
            pt.payprod(s, na, b[0], v)
            s.settle(v)
        pt.norm(s, a, na)
        return v
    n = denominator()
    p = j.make(s, n, False)
    pt.add(s, a[1], a[0])
    for k in (0, 1):
        j.xorprod(s, a[k], p, x[k])
    pt.add(s, a[1], a[0])
    j.clear(s, n, p, False)
    denominator(n)


def short_adj(s, a, b, x, tensor, squared):
    # At the short end some operands have fewer than 4 words. Map a missing bit to
    # zero by restricting the public linear forms, not by padding wires.
    def words_and_masks(z):
        val = whole(z[:2])
        der = (z[2] if len(z) >= 3 else z[1] if len(z) == 2 else [])
        if len(z) >= 4:
            der = der+z[3]
        if len(z) >= 3:
            pt.add(s, z[1], z[2])
        return val, der
    left, dl = words_and_masks(a)
    right, dr = words_and_masks(b)
    t = s.alloc(24)
    pairs = []
    for l, r in ((left, dr), (dl, right)):
        if not l or not r:
            continue
        lm, rm = (1 << len(l))-1, (1 << len(r))-1
        terms = [(u & lm, v & rm, h) for u, v, h in tensor if u & lm and v & rm]
        pairs.append((l, r, terms))
        s.emit_bipartite(l, r, t, terms)
    s.emit_bipartite(t, whole(x[:2]), whole(x[2:]), squared)
    signs = s.hmr(t)
    for l, r, terms in pairs:
        s.pay_bipartite_hmr(l, r, signs, terms)
    s.settle(signs)
    for z in (a, b):
        if len(z) >= 3:
            pt.add(s, z[1], z[2])


def prefix_gate(s, f, g, x, tensor, squared, dual):
    """Fixed generic prefix, including qG reduction and complete restoration."""
    assert len(f) == len(g)+1 and len(g) >= 2
    table = Counter()
    def action(name, op, *args):
        t = s.t_count()
        op(s, *args)
        table[name] += s.t_count()-t
        assert s.live == 852 and not s.hmr_targets
    action('entry', hi_divide, g, f, 2)
    action('entry', quotient_low, f[:2], g[-2:], False)
    a, b = f, g[-2:]+g[:-2]
    undo = []
    if dual:
        pt.add(s, x[1], x[2])
    while True:
        if dual:
            action('derivatives', short_adj, a, b, x, tensor, squared)
        action('values', translate_last if len(b) == 1 else translate, a[:2], b[:2], x[:2])
        if dual:
            action('derivatives', short_adj, a, b, x, tensor, squared)
        if len(b) == 1:
            break
        undo.append((a, b))
        action('reductions', hi_divide, a, b, 0)
        a, b = b, a[:-2]
    if dual:
        pt.add(s, x[1], x[2])
    for a, b in reversed(undo):
        action('restore', hi_divide, a, b, 0, True)
    action('exit', quotient_low, f[:2], g[-2:], True)
    action('exit', hi_divide, g, f, 2, True)
    s.check_clean()
    return dict(table)


def tensors():
    tensor = gates.tensor()
    cols = sq2(np.vstack((1 << np.arange(12, dtype=Z), zero(12))))
    high = sq2(np.vstack((zero(12), 1 << np.arange(12, dtype=Z))))
    cols = [int(a) | (int(b) << 12) for a, b in np.hstack((cols, high)).T]
    def lift(mask):
        return sum(((int(mask) & col).bit_count() & 1) << i for i, col in enumerate(cols))
    return tensor, [(l, lift(r), w) for l, r, w in tensor]

def accept(f, g):
    # Word-only admission predicate to select generic test lanes. The
    # unconditional gate macro has no degree or branch input.
    keep = np.flatnonzero(f[-1] != 0)
    a = f[:, keep]
    b = np.vstack((zero(2, len(keep)), g[:, keep]))
    reduce_inplace(b, a)
    b = b[:-2]
    while len(b):
        k = (b[-1] != 0) & b[:2].any(0)
        keep, a, b = keep[k], a[:, k], b[:, k]
        if len(b) == 1:
            break
        reduce_inplace(a, b)
        a, b = b, a[:-2]
    return keep


def readout(f, raw, i, width):
    # Independent reference, for checking only. q^i Q=F H_low+A.
    # The low i q-digits and the A term are discarded.
    ref = poly(f, raw[:2*i])
    q = pad(ref[2*i:], 2*width)
    return series_div(q, f, width)



def square_ops():
    cols = [j.g.mul24(1 << i, 1 << i) for i in range(24)]
    return j.g.cx_ops_for_rows(j.g.rows_from_cols(cols))


def norm_tap(s, x, reciprocal_norm, y):
    # Current x = t = f²*y0. The coefficient of X in d=1/t
    # is t_1/N(t); accumulate d_1*t² before undoing the scale of y.
    c = s.alloc(12)
    j.xorprod(s, x[1], reciprocal_norm, c)
    ops = square_ops()
    s.apply_linear(whole(x), ops)
    for k in (0, 1):
        j.xorprod(s, x[k], c, y[k])
    s.apply_linear(whole(x), ops[::-1])
    signs = s.hmr(c)
    pt.payprod(s, x[1], reciprocal_norm, signs)
    s.settle(signs)


def invert_low(s, x, y=None, back=False):
    # N(x^-1)=1/N(x). Exchange the roles of the populated norm registers
    # at exit, so the scalar reciprocal and its argument both disappear.
    n = pt.norm(s, x)
    p = j.make(s, n, False)
    if y is not None and not back:
        norm_tap(s, x, p, y)
    pt.add(s, x[1], x[0])
    for v in x:
        j.scale(s, n, p, v, True)
    if y is not None and back:
        norm_tap(s, x, n, y)
    j.clear(s, p, n, False)
    pt.norm(s, x, p)


def change_low(s, f, x):
    fg = whole(f[:2])
    ops = square_ops()
    s.apply_linear(fg, ops)
    quotient_low(s, f[:2], x, False)
    s.apply_linear(fg, ops[::-1])
    invert_low(s, x)


def pivot_and_slide(s, f, g, x, y, tensor, squared, back):
    # (FF')' = d_1 F² + FG at theta. The first tap uses the
    # original y0=x, the second is absorbed into the pivot norm.
    a, b = whole(f[:2]), whole(g[:2])
    def first():
        pt.add(s, x[1], y[0])  # derivative -> q digit
        r = s.alloc(24)
        s.emit_bipartite(a, b, r, tensor)
        s.emit_bipartite(r, whole(x), whole(y), squared)
        debt = s.hmr(r)
        s.pay_bipartite_hmr(a, b, debt, tensor)
        s.settle(debt)
    def scale(pair, inverse):
        ops = square_ops()
        s.apply_linear(a, ops)
        if pair:
            gates.service(s, f[:2], x, y, not inverse, not inverse)
        else:
            quotient_low(s, f[:2], y, inverse)
        s.apply_linear(a, ops[::-1])
    if not back:
        first()
        scale(True, False)
        invert_low(s, x, y)
        scale(False, True)
    else:
        scale(False, False)
        invert_low(s, x, y, True)
        scale(True, True)
        first()


def step_gate(s, f, g, d, back):
    # Replace G by the high grid of qG+dF and d by dF mod q. Fixed
    # ordinary step, no erasure debt crosses the resulting port.
    if back:
        quotient_low(s, f[:2], d, True)
    for k in range(2, len(f)+1):
        if k < len(f):
            j.xorprod(s, d[0], f[k], g[k-2])
        src, constants = [f[k-1]], [1]
        if k & 1 and k < len(f):
            src.append(f[k])
            constants.append(1)
        if not k & 1 and k+1 < len(f):
            src.append(f[k+1])
            constants.append(K)
        t, drop = j.hold(s, src, constants)
        j.xorprod(s, d[1], t, g[k-2])
        drop()
    if not back:
        quotient_low(s, f[:2], d, False)


def pair_gate(inputs, expected, i, sliding):
    tensor, squared = tensors()
    n = inputs.shape[1]
    count = len(inputs)
    assert 4 <= i <= 33 and count == 2*i+5 <= 71
    regs = [list(range(12*k, 12*k+12)) for k in range(count)]
    other = [(1 << n)//3 if k & 1 else (1 << n)//5 for k in range(852-12*count)]
    s = j.g.ExactGateSim(j.pack(inputs)+other, n, 37, 852)
    before = s.v.copy()
    f, g = regs[:i+1], regs[i+1:2*i+1]
    d, y = regs[-4:-2], regs[-2:]
    u, v = d+g, f
    table = {}
    def action(name, op, *args):
        t = s.t_count()
        rec = op(s, *args)
        if rec is not None:
            assert sum(rec.values()) == s.t_count()-t
        table[name] = dict(T=s.t_count()-t, components=rec)
        s.check_clean()
        assert s.live == 852 and not s.hmr_targets
    def left():
        action('initial_projection', prefix_gate, f, g, d+y if sliding else d, tensor, squared, sliding)
    def right():
        if not sliding:
            action('next_projection', prefix_gate, u, v, y, tensor, squared, False)
    def pivot(back):
        if sliding:
            action('pivot_and_slide', pivot_and_slide, f, g, d, y, tensor, squared, back)
        else:
            action('pivot', change_low, f, d)
    left()
    pivot(False)
    action('update', step_gate, f, g, d, False)
    right()
    j.equal(s, u+v+y, expected)
    assert s.v[12*count:852] == other and not s.hmr_targets
    t = s.t_count()
    forward_table = table
    table = {}
    mid, ops = s.next_mid, s.ops.copy()
    phase = j.ag.phase_probe(s, 12*count)
    after = s.ops.copy()
    right()
    action('update', step_gate, f, g, d, True)
    pivot(True)
    left()
    rec = j.ag.measurement(s, before, phase, ops, mid, n, t, s.t_count()-t, after)
    assert sum(row['T'] for row in table.values()) == rec['return_T']
    assert sum(row['T'] for row in forward_table.values()) == rec['forward_T']
    rec.update(rows=n, degree=i, sliding=sliding, ledger_forward=forward_table, ledger_return=table,
               input_sha256=sha(inputs), output_sha256=sha(expected), pending_at_probe=0,
               spectators=852-12*count, active_data_bits=12*count)
    return rec

def common_samples(raw, tape, i):
    # Test lane selection only. Both gate macros have the same polynomial
    # and two untouched raw h words at their entry.
    ok = np.flatnonzero(order_no_zero(tape[:2*i+2]))
    if not len(ok):
        return zero(2*i+5, 0), zero(2*i+5, 0), ok
    f, g = np.ones((1, len(ok)), Z), zero(0, len(ok))
    for k in range(i):
        d = tape[2*k:2*k+2, ok]
        f, g = expand(f, g, d, 0)
    u, v = expand(f, g, tape[2*i:2*i+2, ok], 0)
    yes = np.intersect1d(accept(f, g), accept(u, v), assume_unique=True)
    use = ok[yes]
    f, g = f[:, yes], g[:, yes]
    u, v = u[:, yes], v[:, yes]
    x = raw[2*i:2*i+4, use]
    expected = x[2:] ^ readout(u, raw[:, use], i+1, 1)
    return np.vstack((f, g, x)), np.vstack((u, v, expected)), use


def order_no_zero(tape):
    return tape.reshape(len(tape)//2, 2, -1).any(axis=1).all(axis=0)


def field_rank(rows):
    a = rows.copy()
    k = 0
    cols = []
    for c in range(a.shape[1]):
        hits = np.flatnonzero(a[k:, c])
        if not len(hits):
            continue
        p = k+int(hits[0])
        a[[k, p]] = a[[p, k]]
        a[k] = mul(a[k], inv[a[k, c]])
        v = a[:, c].copy()
        v[k] = 0
        a ^= mul(v[:, None], a[k])
        cols.append(c)
        k += 1
        if k == len(rows):
            break
    assert not a[k:].any()
    return k, cols


def tangent(h, tape):
    # Independent q-digit perturbations. d(F²)=0. The coefficient at q^i
    # of FA is zero by deg(FA)<2i. Thus dd_i=d_i² [q^i] F_i² dH.
    assert h.shape == tape.shape == (70, 1)
    f, g = np.ones((1, 1), Z), zero(0, 1)
    df, dg = zero(1, 70), zero(0, 70)
    eye = np.eye(70, dtype=Z)
    heads, delta = [], []
    for i in range(35):
        d = tape[2*i:2*i+2]
        f2 = poly(f, f)
        c = poly(f2, h, 2*i+2)[2*i:]
        same(inv2(c), d)
        dd = ex(sq2(d), poly(np.broadcast_to(f2, (len(f2), 70)), eye, 2*i+2)[2*i:])
        heads.append((df, dg))
        delta.append(dd)
        df, dg = (poly(df, d) ^ poly(np.broadcast_to(f, (len(f), 70)), dd)
                  ^ np.vstack((zero(2, 70), dg))), df
        f, g = expand(f, g, d, 0)
    jac = np.vstack(delta)
    assert field_rank(jac)[0] == 70
    results = []
    for i in (12, 16, 17, 18, 19, 20, 24, 28, 30):
        df, dg = heads[i]
        for w in (1, 2, 3):
            visible = np.vstack((df[:2*w], dg[:2*w]))[:, :2*i]
            r0, _ = field_rank(visible)
            for k in sorted({min(k, 35-i) for k in (1, 2, 4, 8, 35-i)}):
                full = np.vstack((visible, jac[2*i:2*(i+k), :2*i]))
                r, cols = field_rank(full)
                results.append(dict(i=i, low_q_digits_per_operand=w, clocks=k,
                                    rank_visible=r0, rank_joint=r, extra_field_words=max(0, r-4*w),
                                    columns=cols, matrix_sha256=sha(full)))
    return dict(h_sha256=sha(h), tape_sha256=sha(tape), jacobian_sha256=sha(jac),
                field='GF(4096)', inputs='original q digits of H, fixed suffix from i onward',
                strongest=max(results, key=lambda x:x['extra_field_words']), cuts=results)


def literal(raw, reference):
    global BATCH
    BATCH = False
    try:
        p = forward(raw, Counter())
        y, tape, size = backward(p[0], p[1], Counter())
        for got, want in zip(p, reference, strict=True):
            same(got, want)
        same(raw, y)
        same(tape, p[2])
        same(size, p[3])
    finally:
        BATCH = True


def evaluate(name, rows, basis_pair, pool, wanted):
    fwd, rev, deg = Counter(), Counter(), Counter()
    tagged = {k:hashlib.sha256() for k in ('raw', 'tape', 'padded_FG', 'restored')}
    sel_hash = hashlib.sha256()
    simple = accepted = literal_rows = 0
    for start in range(0, len(rows), 4096):
        sl = slice(start, min(start+4096, len(rows)))
        raw = np.ascontiguousarray(rows[sl, :70].T, dtype=Z)
        h = m.linear(basis_pair[0], raw)
        f, g, t, size = forward(h, fwd)
        y, t2, size2 = backward(f, g, rev)
        same(h, y)
        same(t, t2)
        same(size, size2)
        restored = m.linear(basis_pair[1], y)
        same(raw, restored)
        deg.update(map(int, size))
        for k, item in zip(tagged, (raw, t, np.vstack((f, g)), restored), strict=True):
            tagged[k].update(j.canonical_bytes(item))
        if start == 0:
            limit = dict(historical=14, directed=4, missed_draws=6, synthetic=4, weighted=16)[name]
            literal(h[:, :limit], tuple(a[..., :limit] for a in (f, g, t, size)))
            literal_rows += limit
        if name in ('historical', 'directed', 'weighted'):
            k = 4
            aa, bb, ids = common_samples(h, t, k)
            accepted += len(ids)
            simple += int(order_no_zero(t[:2*k+2]).sum())
            sel_hash.update(np.asarray(start+ids, dtype='<u4').tobytes())
            pool['in'].append(aa)
            pool['out'].append(bb)
        if name == 'weighted':
            if 'tangent' not in pool:
                ids = np.flatnonzero(order_no_zero(t))
                if len(ids):
                    k = int(ids[0])
                    pool['tangent'] = tangent(h[:, k:k+1], t[:, k:k+1])
                    pool['tangent']['weighted_index_zero_based'] = start+k
            if (start//4096) % 5 == 4:
                print('word passes', start+len(raw[0]), flush=True)
    dig = {k:v.hexdigest() for k, v in tagged.items()}
    for k in ('raw', 'tape', 'restored'):
        assert dig[k] == wanted['hashes'][k], (k, dig[k], wanted['hashes'][k])
    hist = {k.removeprefix('span_'):v for k, v in fwd.items() if k.startswith('span_')}
    assert hist == wanted['histogram']
    assert fwd['stops'] == rev['stops'] and fwd['sliding'] == rev['sliding']
    assert all(fwd['span_'+k] == rev['span_'+k] for k in hist)
    assert sum(i*v for i, v in deg.items()) == wanted['counts']['total_degree']
    report = dict(rows=len(rows), hashes=dig, degree={str(k):deg[k] for k in sorted(deg)},
                  forward=dict(fwd), reverse=dict(rev), literal_extra_checks=literal_rows,
                  R13_raw_tape_restored_and_histogram=True, failures=0)
    if name in ('historical', 'directed', 'weighted'):
        report['common_gate_port'] = dict(first_five_simple=simple, accepted=accepted,
                                           excluded=len(rows)-accepted,
                                           accepted_index_sha256_le_u32=sel_hash.hexdigest())
    print('VERIFIED', name, len(rows), 'gate rows', accepted, dig['tape'], flush=True)
    return report


def local_count(i):
    # Formula for the fixed straight-line generic code above, per direction.
    def single(k):
        return 2*(600+84*(k-2)) + 2*sum(228+84*d for d in range(1, k)) + 564*(k-1)+312
    def update(k):
        return 600+372+42*(2*k-1)
    first = single(i)
    next_one = single(i+1)
    extra = 594*(i-1)+396
    base = first+update(i)+next_one
    slide = first+extra+update(i)+750
    return dict(i=i, single_i=first, single_next=next_one, derivative_extension=extra,
                change_and_advance=update(i), slide_increment_forward=750, slide_increment_return=834,
                repeat_per_direction=base, slide_forward=slide, slide_return=slide+84,
                local_difference_both_T=2*(base-slide)-84)


def main():
    data = j.data6()
    assert not data.flags.writeable
    pair = basis()
    gold = read(odd_ref)['VERIFIED']['cohorts']
    pool = {'in':[], 'out':[]}
    parts = {}
    for name in ('historical', 'directed', 'missed_draws', 'synthetic', 'weighted'):
        rows = (m.synthetic().T if name == 'synthetic' else m.missed().T if name == 'missed_draws'
                else data[j.COHORTS[name]])
        parts[name] = evaluate(name, rows, pair, pool, gold[name])
        if name == 'historical':
            probe = pair_gate(pool['in'][0], pool['out'][0], 4, True)
            assert probe['forward_T'] == local_count(4)['slide_forward']
            assert probe['return_T'] == local_count(4)['slide_return']
            print('VERIFIED first gate probe', probe['forward_T'], probe['return_T'], flush=True)
    assert [parts[k]['rows'] for k in parts] == [14, 664, 6, 648, 102400]
    rank = pool['tangent']
    assert rank['strongest']['extra_field_words'] >= 32
    inputs, outputs = np.hstack(pool.pop('in')), np.hstack(pool.pop('out'))
    n = inputs.shape[1]
    assert n == sum(v.get('common_gate_port', {}).get('accepted', 0) for v in parts.values())
    print('testing gates on', n, 'common rows', flush=True)
    sliding = pair_gate(inputs, outputs, 4, True)
    print('VERIFIED one pass', sliding['forward_T'], sliding['peak_Q'], flush=True)
    repeat = pair_gate(inputs, outputs, 4, False)
    print('VERIFIED repeated', repeat['forward_T'], repeat['peak_Q'], flush=True)
    for k in ('input_sha256', 'output_sha256', 'rows', 'peak_Q'):
        assert sliding[k] == repeat[k]
    for rec in (sliding, repeat):
        assert rec['failed_values'] == rec['unclean_scratch'] == rec['failed_phases'] == 0
        assert rec['sign_lane_pairs'] == (rec['HMR_forward']+rec['HMR_return'])*n
        assert rec['peak_Q'] == 888
    counts = [local_count(i) for i in range(4, 34)]
    assert counts[0]['slide_forward'] == sliding['forward_T']
    assert counts[0]['slide_return'] == sliding['return_T']
    assert counts[0]['repeat_per_direction'] == repeat['forward_T'] == repeat['return_T']
    assert counts[0]['local_difference_both_T'] == sum(repeat[k]-sliding[k] for k in ('forward_T', 'return_T'))
    local = dict(scope='Isolated ordinary transition i=4 to 5. All 71 field words occupied, 36 scratch bits. Fixed generic Euclidean degrees, all visited residues are q units. No admission circuit.',
                 input='F4,G4,h4,h5', output='F5,G5,h5+Q5/F5 mod q', selection='historical then directed then weighted',
                 sliding=sliding, repeat=repeat,
                 local_difference_both_T=counts[0]['local_difference_both_T'])
    summary = dict(license='Apache-2.0', benchmark='fixed public Google VQCC DQI Reed-Solomon, t=35',
                   interface='Original q-power slots. From 70 moments to the padded right pair, then from this pair alone to all moments.',
                   scope='All-branch packed word schedule. Isolated generic full gate transition only at i=4.',
                   samples={k:v['rows'] for k, v in parts.items()},
                   projected_Q_over_F='XOR directly into the next raw words, no stored inverse polynomial',
                   total_rows=sum(row['rows'] for row in parts.values()),
                   references=['R11/chair/fold.py field and maps', 'R11/max_pair24/check.py norm and HMR',
                               'R12/chair/digit.py 99-CCX product', 'R13/chair/TAPE.md and receipts/odd.json',
                               'R14/max_foldjet/check.py field arithmetic and directed generators',
                               'R16/chair/DERIVATION.md padding', 'R17/chair/power_four.py and R22/chair/central.py as context'],
                   raw_tape_reverse_hashes_R13=True, gates=local)
    ver = dict(**summary, cohorts=parts, differential=rank,
               method='Consecutive Euclidean remainders. Merge a nonunit edge pair, conjugate the residue shift on the actual tail, then slide one adjacent step.',
               circuit_scope='No classical sign is sampled. Probe between the two directions and check every HMR coefficient. Windows longer than two and exceptional control routing tested on words only.')
    proj = dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
                global_gate_claim=False, outside_verification='no contest operations',
                rank_interpretation='Rational/algebraic algorithms over variable moments. With only w low q digits of both F,G visible and fixed future inputs, at least rank_joint minus 4w extra base-field words for these clocks. No finite Boolean or general gate lower bound.',
                counts_generic=counts,
                counts_scope='Gate simulation at i=4 only. Other rows are formulas for the two local implementations. No decoder sum.',
                missing=['coherent choice of degree, units, jumps and stop', 'global layout, terminal processing and all other gates'])
    hand = dict(**summary, build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
                differential_cut=rank['strongest'], differential_model=proj['rank_interpretation'],
                gate_selection={k:v['common_gate_port'] for k, v in parts.items() if 'common_gate_port' in v},
                weighted=parts['weighted'], missing=proj['missing'], runner=r'python -I -B ..\guard.py check.py')
    for file, value in (('receipt.json', dict(VERIFIED=ver, PROJECTED=proj)), ('handoff.json', hand)):
        Path(file).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print('VERIFIED', summary['total_rows'], local['local_difference_both_T'], rank['strongest'], flush=True)


if __name__ == '__main__':
    main()

