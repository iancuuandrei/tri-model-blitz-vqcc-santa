# SPDX-License-Identifier: Apache-2.0
r"""Public 35-place DQI instance. One row of 71 F words; no oracle inputs.
Run from max_tape via python -I -B ..\guard.py check.py with the CPU prefix.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
LAB = ROUND.parent
sys.path.insert(0, str(LAB / 'free_width_arch_12' / 'chair'))
import deferred as r
pt = r.pt
F, sq, inv = r.mul, r.sq, r.I
D, N, W = 2048, 35, 70
INT = np.int32
delta = F(D, np.arange(4096, dtype=INT))
ledger = None


def eq(x, y):
    assert x.shape == y.shape and np.array_equal(x, y), (
        x.shape, y.shape, np.argwhere(x != y)[:3])


def star(x):
    y = x.copy()
    y[..., 0, :] ^= y[..., 1, :]
    return y


def mul(x, y):
    # E=F[theta], two F words. The extension axis is penultimate.
    a, b = x[..., 0, :], x[..., 1, :]
    u, v = y[..., 0, :], y[..., 1, :]
    au = F(a, u)
    if ledger is not None:
        ledger['E_product'] += int(au.size)
    return np.stack((au ^ delta[F(b, v)], au ^ F(a ^ b, u ^ v)), axis=-2)


def rec(x):
    # Totalized scalar reciprocal. Never an inversion of a series.
    a, b = x[0], x[1]
    n = sq(a) ^ F(a, b) ^ delta[sq(b)]
    if ledger is not None:
        ledger['E_inverse'] += int(n.size)
    return F(star(x), np.where(n, inv[n], 0))


def moments_matrix():
    # Coefficient functional (X+theta)^(34-j) (X+bar(theta))^(35+j).
    # All rows are computed from scratch, independently of placed.py.
    mat = np.zeros((W, W), INT)
    for j in range(N):
        a = mat[2*j:2*j+2]
        a[0, 0] = 1
        for k in range(W-1):
            u, v = a.copy()
            a[0] = delta[v]
            a[1] = u ^ v
            if k >= N-1-j:
                a[0] ^= u
                a[1] ^= v
            a[0, 1:] ^= u[:-1]
            a[1, 1:] ^= v[:-1]
    return mat


def invert(a):
    # Record reversible elementary row operations, also used on wires.
    n = len(a)
    w = np.hstack((a, np.eye(n, dtype=INT)))
    ops = []
    for i in range(n):
        k = i + int(np.flatnonzero(w[i:, i])[0])
        if i != k:
            w[[i, k]] = w[[k, i]]
            ops.append(('swap', i, k, 0))
        v = int(inv[w[i, i]])
        if v != 1:
            w[i] = F(v, w[i])
            ops.append(('scale', i, i, v))
        c = w[:, i].copy()
        c[i] = 0
        for k in np.flatnonzero(c):
            ops.append(('add', i, int(k), int(c[k])))
        w ^= F(c[:, None], w[i])
    eq(w[:, :n], np.eye(n, dtype=INT))
    return w[:, n:], ops


def linear(a, x):
    y = np.zeros_like(x)
    for i, row in enumerate(a):
        inds = np.flatnonzero(row)
        y[i] = np.bitwise_xor.reduce(F(row[inds, None], x[inds]), axis=0)
    return y


def unfold(v):
    # A homogeneous polynomial of declared degree k has exactly k+1 F
    # coordinates. The second half below is only a word-simulator view.
    k, n = v.shape
    a = np.empty((k, 2, n), INT)
    h = k//2
    a[:h] = v[:2*h].reshape(h, 2, n)
    if k & 1:
        a[h, 0] = v[-1]
        a[h, 1] = 0
    a[k-h:] = star(a[:h][::-1])
    return a


def fold(a):
    eq(a, star(a[::-1]))
    return a.reshape(-1, a.shape[-1])[:len(a)]


def plus_d(z, a, d):
    # Upper and lower halves are conjugate-reflections. Only compute
    # the independent inner coefficients of (d+bar d t)*a + t*z.
    l = len(a)+1
    h = (l+1)//2
    out = np.empty((l, 2, a.shape[-1]), INT)
    out[:h] = mul(a[:h], d)
    if h > 1:
        out[1:h] ^= mul(a[:h-1], star(d)) ^ z[:h-1]
    out[h:] = star(out[:l-h][::-1])
    return out


def peel(c, a):
    d = mul(c[0], rec(a[0]))
    h = (len(c)-1)//2
    b = np.empty((len(c)-2, 2, c.shape[-1]), INT)
    if h:
        b[:h] = c[1:h+1] ^ mul(a[1:h+1], d) ^ mul(a[:h], star(d))
        b[h:] = star(b[:len(b)-h][::-1])
    return b, d


def tail(c, y, skip):
    # Prefix of y is read-only here. Equivalent in place in descending j.
    # This array loop vectorizes the independent arithmetic by tap.
    p = len(y)
    z = mul(y[skip:], c[0])
    for h in range(1, min(p, len(c))):
        k = max(skip, h)
        z[k-skip:] ^= mul(y[k-h:p-h], c[h])
    return z


def solve(b, z):
    # Increasing order, with just b[0]^-1 and no reciprocal power series.
    if len(b) == 1:
        assert (b[0, 0] == 1).all() and not b[0, 1].any()
        return z
    p = rec(b[0])
    for i in range(len(z)):
        z[i] = mul(p, z[i])
        k = min(len(z)-i, len(b))
        if k > 1:
            z[i+1:i+k] ^= mul(b[1:k], z[i])
    return z


def head(x, i):
    return (unfold(x[:i+1]), unfold(x[i+1:2*i+1]),
            x[2*i+1:].reshape(N-i, 2, -1))


def joined(a, b, y):
    return np.vstack((fold(a), fold(b), y.reshape(2*len(y), a.shape[-1])))


def first_zero(y):
    nonzero = y.any(axis=1)
    return np.where(nonzero.all(axis=0), len(y), (~nonzero).argmax(axis=0))


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype='<u2').tobytes()).hexdigest()



def wires_linear(s, words, ops, back):
    # ops reduces the input matrix to the identity.
    for op, i, k, v in (ops if back else reversed(ops)):
        if op == 'swap':
            s.swap(words[i], words[k])
        elif op == 'scale':
            s.apply_linear(words[i], r.linear_ops(v if back else int(inv[v])))
        else:
            r.axpy(s, words[i], words[k], v)


def conjugate_add(s, a, b):
    pt.add(s, a[0], b[0])
    pt.add(s, a[1], b[0])
    pt.add(s, a[1], b[1])


def sq24(s, a, back=False):
    if not back:
        r.sqrt_words(s, a, True)
    r.axpy(s, a[1], a[0], D)
    if back:
        r.sqrt_words(s, a, False)


def replace_product(s, factor, z):
    out = s.alloc(len(z))
    r.xorprod(s, factor, z, out)
    s.swap(out, z)
    return s.hmr(out)


def shear(s, x, y, z):
    # z += x*y^2 on disjoint words. The same operation erases the term.
    sq24(s, y)
    s.emit_bipartite(r.both(x), r.both(y), r.both(z), r.tensor())
    sq24(s, y, True)


def unscale(s, x, n, p, extra):
    # Apply 1/x^2 to one or two targets using the norm already needed
    # by the inversion. n,p on entry are in tower basis.
    pt.tower(s, n, True)
    pt.tower(s, p, True)
    r.sqrt_words(s, [p, n], True)
    for y, _, _ in extra:
        for z in y:
            signs = replace_product(s, p, z)
            pt.payprod(s, n, z, signs)
            s.settle(signs)
    r.sqrt_words(s, [p, n], False)
    pt.tower(s, p)
    pt.tower(s, n)
    sq24(s, x)
    for y, old, forward in extra:
        s.pay_bipartite_hmr(r.both(x), r.both(y), old, r.tensor())
        s.settle(old)
        pt.pay(s, forward, r.both(y))
    sq24(s, x, True)
    if len(extra) == 2:
        shear(s, x, extra[0][0], extra[1][0])

def inv24(s, x, prior=None, extra=None):
    # In-place inversion (including zero). The forward visit carries
    # only three arrays of measurement IDs, not any quantum registers.
    n = pt.norm(s, x)
    pt.tower(s, n)
    t = pt.subnorm(s, n)
    pt.tower(s, t)
    q = pt.subnorm(s, t)
    r.g.emit_inv3_inplace(s, q)
    u, td = pt.cut(s, t, q)
    pt.subnorm(s, u, s.hmr(q))
    if prior is not None:
        pt.replay_cut(s, u, prior[0])
    pt.tower(s, u, True)
    if prior is None:
        p, nd = pt.cut(s, n, u)
    else:
        p = s.alloc(12)
        pt.add(s, n[6:], n[:6])
        r.xorprod(s, n[:6], u, p[:6])
        r.xorprod(s, n[6:], u, p[6:])
        pt.add(s, n[6:], n[:6])
    pt.subnorm(s, p, s.hmr(u))
    if prior is not None:
        pt.replay_cut(s, p, prior[1])
    if extra is not None:
        unscale(s, x, n, p, extra)
    pt.tower(s, p, True)
    pt.add(s, x[1], x[0])
    xd = replace_product(s, p, x[0]) + replace_product(s, p, x[1])
    if prior is None:
        pt.norm(s, x, p)
        return td, nd, xd
    pt.replay_cut(s, r.both(x), prior[2])
    pt.tower(s, n, True)
    pt.payprod(s, n, x[0], xd[:12])
    pt.payprod(s, n, x[1], xd[12:])
    s.settle(xd)
    # Backward debts paid by n=conj(p)*Norm(n), then down to 3 bits.
    pt.tower(s, n)
    pt.tower(s, p)
    t = pt.subnorm(s, n)
    pt.tower(s, t)
    pt.replay_cut(s, t, td)
    pt.tower(s, t, True)
    pt.inverse_sign(s, p, t, s.hmr(n))
    pt.tower(s, t)
    e = pt.subnorm(s, t)
    u = pt.subnorm(s, p)
    pt.tower(s, u)
    pt.inverse_sign(s, u, e, s.hmr(t))
    v = pt.subnorm(s, u)
    pt.pay_inv3(s, v, s.hmr(e))
    pt.subnorm(s, u, s.hmr(v))
    pt.tower(s, u, True)
    pt.subnorm(s, p, s.hmr(u))
    pt.tower(s, p, True)
    pt.norm(s, x, p)


def opening(s, regs, size, prior=None):
    assert size in (2, 3)
    digits = [regs[2*i:2*i+2] for i in range(size)]
    price, books = {}, []
    clocks = range(size) if prior is None else range(size-1, -1, -1)
    for i in clocks:
        start = s.t_count()
        a, rest = digits[i], digits[i+1:]
        if not rest:
            if prior is None:
                books.append(inv24(s, a))
            else:
                inv24(s, a, prior[i])
        else:
            if prior is not None:
                conjugate_add(s, a, rest[0])
            z = s.alloc(1)
            r.zero(s, r.both(a), z)
            s.cx(z, a[0][0])
            if prior is None:
                da = inv24(s, a)
                if len(rest) == 2:
                    shear(s, a, rest[0], rest[1])
                sq24(s, a)
                dm = [r.mul_digit(s, a, b, False) for b in rest]
                sq24(s, a, True)
                books.append((da, dm))
            else:
                da, dm = prior[i]
                sq24(s, a)
                extra = [(b, r.mul_digit(s, a, b, True), h)
                         for b, h in zip(rest, dm, strict=True)]
                sq24(s, a, True)
                inv24(s, a, da, extra)
            s.cx(z, a[0][0])
            r.zero(s, r.both(a), z)
            s.release(z)
            if prior is None:
                conjugate_add(s, a, rest[0])
        price[str(i)] = s.t_count()-start
    return (price, books) if prior is None else price


def first_three(s):
    # Independent first-three port for zero-pivot escape lanes. Ordinary
    # lanes are also compared directly to the saved chair tape.
    def unit(a):
        u = a.copy()
        u[0, ~a.any(axis=0)] = 1
        return u
    u, v, w = s[:2], s[2:4], s[4:6]
    d = rec(u)
    e = rec(mul(mul(unit(d), unit(d)), v) ^ star(d))
    c = mul(unit(d), unit(e))
    f = rec(mul(mul(c, c), w ^ mul(unit(d), mul(v, v))) ^ star(e))
    return np.vstack((d, e, f))

def planes(x):
    return [int.from_bytes(np.packbits((v >> k) & 1, bitorder='little').tobytes(),
                           'little') for v in x for k in range(12)]


def gate(raw, want, ops, size):
    n = raw.shape[1]
    regs = [list(range(12*i, 12*(i+1))) for i in range(W)]
    s = r.g.ExactGateSim(planes(raw), n, 37, 840)
    before = s.v.copy()
    wires_linear(s, regs, ops, False)
    assert s.t_count() == 0
    fwd, debt = opening(s, regs, size)
    assert s.live == 840 and not any(s.v[i] for i in s.spare)
    expected = planes(want)
    for k, u in enumerate(expected):
        assert s.v[k] == u, (k, (s.v[k] ^ u).bit_count())
    mid, old, a = s.next_mid, s.ops.copy(), s.t_count()
    pending = len(s.hmr_targets)
    phase = r.ag.phase_probe(s, 840)
    after = s.ops.copy()
    back = opening(s, regs, size, debt)
    wires_linear(s, regs, ops, True)
    assert a == sum(fwd.values()) and s.t_count()-a == sum(back.values())
    ans = r.ag.measurement(s, before, phase, old, mid, n, a, s.t_count()-a, after)
    ans.update(parts_forward=fwd, parts_return=back, pending_at_probe=pending,
               input_sha256=sha(raw.T), output_sha256=sha(want.T))
    return ans


def prefix_to_digits(x, used):
    for i in range(int(used.max()), 0, -1):
        ids = np.flatnonzero(used >= i)
        a, b = unfold(x[:i+1, ids]), unfold(x[i+1:2*i+1, ids])
        g, d = peel(a, b)
        x[:2*i+1, ids] = np.vstack((fold(b), fold(g), d))
    assert (x[0] == 1).all()


def digits_to_prefix(x, used):
    for i in range(int(used.max())):
        ids = np.flatnonzero(used > i)
        b, g = unfold(x[:i+1, ids]), unfold(x[i+1:2*i+1, ids])
        a = plus_d(g, b, x[2*i+1:2*i+3, ids])
        x[:2*i+3, ids] = np.vstack((fold(a), fold(b)))


def tip(x, used, end, reverse=False):
    # Final 1 or 2 positions. Never grow the polynomial prefix further.
    loc = np.flatnonzero((used == end) & x[2*end+1:2*end+3].any(axis=0))
    if not len(loc):
        return
    b, g, y = head(x[:, loc], end)
    new = rec(mul(b[0], y[0]))
    d, s = (y[0], new) if reverse else (new, y[0])
    x[2*end+1:2*end+3, loc] = new
    if end == N-2:
        a = mul(d, b[0])
        a1 = mul(d, b[1]) ^ mul(star(d), b[0]) ^ g[0]
        if reverse:
            eta = mul(b[0], rec(mul(y[1], a)))
            last = mul(eta ^ mul(a1, s), s)
        else:
            eta = mul(a, y[1]) ^ mul(a1, s)
            last = mul(b[0], rec(mul(a, eta)))
        x[-2:, loc] = last


def block_forward(s, span, cuts=None):
    assert span in (2, 3)
    end = N-N%span
    n = s.shape[1]
    x = np.vstack((np.ones((1, n), INT), s))
    used = np.full(n, end, INT)
    if cuts is not None:
        cuts.append(x.copy())
    for i in range(0, end, span):
        ids = np.flatnonzero(used == end)
        if not len(ids):
            break
        b, g, y = head(x[:, ids], i)
        a, z = b, g
        for h in range(span):
            # B[0] Y_(i+h)[0] equals [t^h](F_(i+h) Y_i).
            if h == 0:
                u = y[0]
            else:
                u = mul(a[0], y[h])
                for j in range(1, h+1):
                    u ^= mul(a[j], y[h-j])
            active = u.any(axis=0)
            if not active.all():
                cold = ~active
                used[ids[cold]] = i+h
                if h:
                    v = solve(b[..., cold], tail(a[..., cold], y[..., cold], h))
                    assert not v[0].any()
                    x[:, ids[cold]] = joined(a[..., cold], z[..., cold], v)
                ids = ids[active]
                if not len(ids):
                    break
                b, a, z, y, u = (v[..., active] for v in (b, a, z, y, u))
            top = rec(u) if h == 0 else mul(b[0], rec(u))
            d = mul(top, rec(a[0]))
            z, a = a, plus_d(z, a, d)
            eq(a[0], top)
        if len(ids):
            if cuts is not None:
                assert len(ids) == n
            v = solve(b, tail(a, y, span))
            x[:, ids] = joined(a, z, v)
        if cuts is not None:
            cuts.append(x.copy())
    tip(x, used, end)
    if cuts is not None:
        cuts.append(x.copy())
    prefix_to_digits(x, used)
    if cuts is not None:
        cuts.append(x.copy())
    t = x[1:].reshape(N, 2, -1)
    m = first_zero(t)
    eq(np.minimum(m, end), used)
    return t, m


def block_reverse(t, span):
    # No forward selectors, length, moments, or prefix state are passed.
    end = N-N%span
    n = t.shape[-1]
    used = np.minimum(first_zero(t), end)
    x = np.vstack((np.ones((1, n), INT), t.reshape(W, n)))
    digits_to_prefix(x, used)
    tip(x, used, end, True)
    for i in range(end-span, -1, -span):
        for h in range(1, span+1):
            ids = np.flatnonzero(used == i+h if h != span else used >= i+h)
            if not len(ids):
                continue
            c, a, v = head(x[:, ids], i+h)
            b, g = c, a
            # Assemble the short low numerator independently from the
            # last h-1 digits, in reverse order by continuant symmetry.
            low = np.zeros((1, 2, len(ids)), INT)
            low[0, 0] = 1
            prev = low[:0]
            for j in range(h):
                z, d = peel(b, g)
                b, g = g, z
                if j+1 < h:
                    prev, low = low, plus_d(prev, low, d)
            rhs = np.concatenate((low, tail(b, v, 0) if i else v))
            x[:, ids] = joined(b, g, solve(c, rhs))
    assert (x[0] == 1).all()
    return x[1:]


def rank(vectors):
    basis = {}
    for x in vectors:
        while x:
            k = x.bit_length()
            if k not in basis:
                basis[k] = x
                break
            x ^= basis[k]
    return len(basis)


def include_products(states, span):
    # Test the compact implementation separately. Starting with ONLY
    # the new prefix and the unconsumed OLD tail, regenerate all consumed
    # head words from the new prefix, then replay both triangular actions.
    chain = [states[0]]
    for i in range(0, N-N%span, span):
        old = states[i//span]
        new = states[i//span+1]
        cut = 2*(i+span)+1
        x = np.vstack((new[:cut], old[cut:]))
        m = i+span
        c, a, high = head(x, m)
        inner, last = peel(c, a)
        if span == 3:
            b, e = peel(a, inner)
            # L=(last+bar(last)t)(e+bar(e)t)+t.
            lo0 = mul(last, e)
            lo1 = mul(last, star(e)) ^ mul(star(last), e)
            lo1[0] ^= 1
            low = np.stack((lo0, lo1, star(lo0)))
        else:
            b = inner
            low = np.stack((last, star(last)))
        recovered = solve(c, low.copy())
        eq(recovered.reshape(2*span, -1), old[2*i+1:cut])
        # Reuse the tail slots in decreasing order, not a second series.
        for j in range(len(high)-1, -1, -1):
            z = mul(c[0], high[j])
            for k in range(1, min(len(c), j+span+1)):
                z ^= mul(c[k], high[j-k] if j >= k else recovered[j+span-k])
            high[j] = z
        if i:
            chain.append(x.copy())
        solve(b, high)
        eq(x, new)
        chain.append(new)
    return chain+states[-2:]

def ranks(s, span, split=False):
    states = []
    t, m = block_forward(s, span, states)
    assert (m == N).all()
    eq(block_reverse(t, span), s)
    if split:
        states = include_products(states, span)
    rows = s.shape[1]
    data = [(1 << rows)-1, *planes(states[0])]
    a = rank(data)
    out = []
    for i, x in enumerate(states[1:]):
        nxt = [(1 << rows)-1, *planes(x)]
        b = rank(nxt)
        u = rank(data+nxt)
        out.append(dict(step=i, before=a, after=b, joint=u,
                        fresh_forward=u-a, fresh_return=u-b))
        a, data = b, nxt
    return out


def witness(s, span):
    global ledger
    ledger = Counter()
    t, m = block_forward(s, span)
    assert m[0] == N
    fwd = dict(ledger)
    ledger = Counter()
    eq(block_reverse(t, span), s)
    back = dict(ledger)
    ledger = None
    return dict(forward=fwd, reverse=back)

def file_sha(p):
    z = hashlib.sha256()
    with p.open('rb') as f:
        for buf in iter(lambda: f.read(1024*1024), b''):
            z.update(buf)
    return z.hexdigest()


def projected(stats, span):
    # Assumes no table of unpaid nonlinear functions at cuts. A carried
    # bit can negate at most one dimension of the next innovation bound.
    def lower(carry, cuts):
        count = sum((max(0, cut[k]-carry)+11)//12
                    for cut in cuts for k in ('fresh_forward', 'fresh_return'))
        return count*42
    cuts = stats['binary_rank']
    split = stats['product_rank']
    w = stats['counts']
    price = sum(99*x['E_product']+228*x['E_inverse'] for x in w.values())
    upd = [N-i-span for i in range(0, N-span+1, span)]
    steps = sum(upd)+sum(upd[1:])
    return dict(word_straight_line_T=price,
                separate_tail_diagonals_E_one_way=steps,
                separate_tail_only_floor_T=4*42*steps,
                all_cuts_no_carry_floor_T=lower(0, cuts),
                all_cuts_allow_37_bits_floor_T=lower(37, cuts),
                block_cuts_only_floor_T=lower(0, cuts[:-2]),
                split_product_no_carry_floor_T=lower(0, split),
                split_product_allow_25_bits_floor_T=lower(25, split),
                split_product_allow_37_bits_floor_T=lower(37, split))


def main():
    a = moments_matrix()
    ai, ops = invert(a)
    eq(linear(a, ai), np.eye(W, dtype=INT))
    meta = json.loads((ROUND/'receipts'/'placed.json').read_text(encoding='utf-8-sig'))['VERIFIED']
    fp = ROUND/'tmp'/'placed.bin'
    assert file_sha(fp) == meta['fixture']
    ref = np.memmap(fp, mode='r', dtype='<u2').reshape(-1, 180)
    all_raw = np.empty((W, 103078), dtype=np.uint16)
    all_mid = np.empty_like(all_raw)
    third = np.empty((2, all_raw.shape[1]), dtype=np.uint16)
    counts, start, off = {}, 0, 0
    sample = np.zeros((W, 2048), INT)
    filled = 0
    sel = []
    src = r.data6()
    for name in ('historical', 'directed', 'weighted'):
        actual = src[r.COHORTS[name]]
        sums = Counter()
        dig = {k:hashlib.sha256() for k in ('raw', 'restored', 'tape', 'extended', 'all_raw', 'all_restored')}
        modes = Counter()
        for pos in range(0, len(actual), 4096):
            raw = actual[pos:pos+4096, :W].T.astype(INT)
            n = raw.shape[1]
            s = linear(a, raw)
            t, m = block_forward(s, 3)
            v = block_reverse(t, 3)
            eq(v, s)
            got = linear(ai, v)
            eq(got, raw)
            other, mm = block_forward(s, 2)
            eq(mm, m)
            eq(other, t)
            eq(block_reverse(other, 2), s)
            ok = ~((np.arange(N)[:, None] > m) & t.any(axis=1)).any(axis=0)
            k = int(ok.sum())
            tt = t.reshape(W, n)
            eq(tt[:, ok].T, ref[off:off+k, :W])
            off += k
            for key, x in zip(dig, (raw[:,ok], got[:,ok], tt[:,ok], tt, raw, got), strict=True):
                dig[key].update(np.ascontiguousarray(x.T, dtype='<u2').tobytes())
            sums.update(rows=n, supported=k, rejected=n-k, roots=int(m[ok].sum()),
                        idle=int((N-m[ok]).sum()), all_restored=n)
            modes.update(map(int, m[~ok]))
            sub = slice(start, start+n)
            all_raw[:, sub] = raw
            want = s.copy()
            want[:4] = tt[:4]
            stop = m == 0
            want[2:4, stop] = rec(s[2:4, stop])
            sums['first_zero_second_nonzero'] += int(want[2:4,stop].any(axis=0).sum())
            z = first_three(s)
            eq(z[:4], want[:4])
            eq(z[:, ok], tt[:6, ok])
            third[:, sub] = z[4:6]
            all_mid[:, sub] = want
            start += n
            if name == 'weighted' and filled < sample.shape[1]:
                j = np.flatnonzero(m == N)[:sample.shape[1]-filled]
                sample[:, filled:filled+len(j)] = s[:, j]
                sel.extend((pos+j).tolist())
                filled += len(j)
            if name == 'weighted' and (pos == 0 or sums['rows'] % 32768 == 0):
                print('verified words', name, sums['rows'], flush=True)
        for key, value in meta['cohorts'][name]['counts'].items():
            assert sums[key] == value, (key, sums[key], value)
        hashes = {k:z.hexdigest() for k,z in dig.items()}
        for k in ('raw', 'tape', 'restored'):
            assert hashes[k] == meta['cohorts'][name]['hashes'][k], (k, hashes[k])
        counts[name] = dict(counts=dict(sums), hashes=hashes, first_gap=dict(sorted(modes.items())))
        print(name, dict(sums), flush=True)
    assert off == len(ref) and start == 103078 and filled == 2048
    del ref, actual, src
    studies = {}
    floors = {}
    for span in (2, 3):
        tag = 'pairs' if span == 2 else 'triples'
        stats = dict(counts=witness(sample[:, :1], span), binary_rank=ranks(sample, span))
        stats['product_rank'] = ranks(sample, span, True)
        studies[tag] = stats
        floors[tag] = projected(stats, span)
        print(tag, stats['counts'], floors[tag], flush=True)
    physical = gate(all_raw, all_mid, ops, 2)
    assert (physical['peak_Q'], physical['forward_T'], physical['return_T']) == (877, 529, 697)
    assert physical['sign_lane_pairs'] == 448*103078
    print('physical', physical, flush=True)
    all_mid[4:6] = third
    three = gate(all_raw, all_mid, ops, 3)
    assert (three['peak_Q'], three['forward_T'], three['return_T']) == (877, 1064, 1442)
    print('three', three, flush=True)
    verified = dict(
        scope='Fixed public DQI. Moments to the exact q tape at unit pivots; after a gap the residual is kept behind a zero separator. Both block lengths independently reversed.',
        cohorts=counts, reference_sha256=meta['fixture'],
        moments_matrix_sha256=sha(a), inverse_matrix_sha256=sha(ai),
        linear_row_operations=len(ops), word_boundary_F=71, rank_rows=filled,
        rank_sample='First 2048 full-length weighted rows in source order',
        rank_indices_sha256=hashlib.sha256(np.asarray(sel, dtype='<u4').tobytes()).hexdigest(),
        witness_index_zero_based=sel[0], studies=studies,
        gate_scope='All 70 raw words to d0,d1,d2,Y0[3:] or d0,d1,Y0[2:] and back, including a probe phase. At a zero pivot use unit only as the multiplier. Outside the unit/stop domain this is a reversible extension. No further digits on gates.',
        gate_two=physical, gate_three=three)
    proj = dict(build=False, new_score=None, net_saving=None, exact_T=None, exact_Q=None,
        targets_T_strict=[74000, 91000], maximum_Q=877, target_achieved=False,
        model='Independent cuts. At least 42 T per nonlinear primitive adding at most 12 binary dimensions. Pair and triple states include compressed prefix. A charged inverse has 3 base products plus 102 T in the straight-line arithmetic proxy. E product 99 T. No physical upper bound implied.',
        prices=floors,
        missing=['in-place tail filters, head and prefix updates', 'coherent gap and stop handling',
                 'gate cleanup after the isolated opening', 'global wiring, monitoring and qualification'])
    hand = dict(license='Apache-2.0', method='Homogeneous filtered numerator with three-digit prefix cuts',
        build=False, net_saving=None, new_score=None, target_achieved=False,
        verified_rows=start, placed_matches=off, weighted=counts['weighted'],
        opening=three, two_digit_opening=physical, projected=proj,
        next_test='Fuse the implicit last partial block with the prefix-to-tape conversion. Test a single three-digit boundary at i=15 with the lower triangular product and solve fused; require all HMR signs and 877 Q.',
        runner=r'python -I -B ..\guard.py check.py')
    for file, obj in [('receipt.json', dict(VERIFIED=verified, PROJECTED=proj)), ('handoff.json', hand)]:
        (HERE/file).write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()

