# SPDX-License-Identifier: Apache-2.0
"""Paired q-adic product transitions on the fixed public Google DQI problem.
Clean-room. Use the round 27 CPU guard. No gate list or benchmark build.
"""
import hashlib
import json
import sys
from pathlib import Path
from collections import Counter
from functools import cache

import numpy as np

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
sys.path.insert(0, str(ROUND/'chair'))
import product as m
import first as one
B, Z, N = m.B, m.Z, 35
zero, prod, inv, order, groups, eq = m.zero, m.prod, m.iv, m.order, m.part, m.eq


def saved(tag):
    return json.loads((ROUND/'receipts'/(tag+'.json')).read_text('utf-8-sig'))['VERIFIED']


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def square(x, length):
    """Squaring in the q-adic polynomial basis, including X^2 = q + X + 2048."""
    out = zero(length, 2, x.shape[-1])
    v = m.sq(x[:(length+1)//2])
    v[:, 0] ^= m.kap[v[:, 1]]
    out[:2*len(v):2] = v
    out[1:2*len(v):2, 0] = v[:length//2, 1]
    return out


def column(f, g, i, e, d):
    j = i + 2*e + 1
    a, b = B.fg_step_q(f, g, d, e)
    assert not a[j//2+1:].any() and not b[(j+1)//2:].any()
    return a[:j//2+1], b[:(j+1)//2]


def uncolumn(a, b, j, e):
    """Remove a whole odd block using only the two output polynomials."""
    i = j - 2*e - 1
    assert i >= 0 and not b[:e].any()
    f = b[e:]
    assert len(f) == i//2+1
    d = prod(a, inv(f, e+1), e+1)
    assert d[0].any(0).all()
    residue = prod(d, f, len(a))
    residue ^= a
    assert not residue[:e+1].any()
    g = residue[e+1:]
    assert len(g) == (i+1)//2
    return f, g, d


def product_shear(t, f, g, r, undo):
    """j>=r: t_j += [q^(j+r-1)] fg t^2. For r=0 this is qfg t^2.
    The highest source is floor((j+r-1)/2) < j. No overwritten reads.
    """
    L = len(t)
    if r >= L or not len(g):
        return
    c = prod(g, f, min(L+r-1, len(f)+len(g)))
    sources = range((L+r)//2)
    for k in (sources if undo else reversed(sources)):
        start = 2*k-r+1
        lo = max(r-start-1, 0)
        hi = min(len(c), L-start)
        if hi <= lo:
            continue
        low, high = m.square_digit(t[k], c[lo:hi])
        a = max(r-start, lo)
        if a < hi:
            assert start+a > k
            t[start+a:start+hi] ^= low[a-lo:]
        b = min(L-start-1, hi)
        if lo < b:
            assert start+lo+1 > k
            t[start+lo+1:start+b+1] ^= high[:b-lo]


def second_window(t, f, a, e, take):
    """Leading digits of Y1, without forming U or V. a is F1."""
    w = t[e:e+e+1+take]
    u = prod(f, a, min(len(w), len(f)+len(a)))
    v = w ^ prod(u, square(w, len(w)), len(w))
    assert not v[:e+1].any()
    return v[e+1:]


def offset(t, r, f, e, z, b):
    """C D / F^2 = q^(2e+z) b / F^2 for odd orders e,z."""
    if b is None or len(t) == r or len(f) == 1:
        # For F=1 the polynomial CD has degree below 2(2r-1).
        return
    lo = 2*r-1-(2*e+z)
    n = len(t)-r+lo
    fi = inv(f, (n+1)//2)
    t[r:] ^= prod(b, square(fi, n), n)[lo:]


def transport(t, f, u, v, r, e, z, b, undo):
    # q^(2r-1) Y2 = q^(r-1) T + F2 G2 T^2 + C D / F^2.
    # The affine offset must be reversed before the ascending shear.
    if undo:
        offset(t, r, f, e, z, b)
    product_shear(t, u, v, r, undo)
    if not undo:
        offset(t, r, f, e, z, b)


def prefix(f, u, r, e, b):
    # q^r F F2 T2 = F F2 T + C. Thus T mod q^r = C / (F F2).
    t = zero(r, 2, f.shape[-1])
    frac = inv(prod(f, u, r-e), r-e)
    t[e:] = frac if b is None else prod(b, frac, r-e)
    return t


def empty(n):
    return zero(19, 2, n), zero(18, 2, n), zero(N, 2, n)


def write(F, G, Y, pos, ix, i, f, g, y):
    F[:, :, ix] = 0
    G[:, :, ix] = 0
    Y[:, :, ix] = 0
    F[:len(f), :, ix] = f
    G[:len(g), :, ix] = g
    Y[:len(y), :, ix] = y
    pos[ix] = i


def log(stats, i, e, z, n):
    stats[(i, e, z)] += n


def paired(H):
    n = H.shape[-1]
    F, G, Y = empty(n)
    F[0, 0] = 1
    Y[:] = H
    pos, stats = zero(n), Counter()
    for i in range(0, N, 2):
        loc = np.flatnonzero(pos == i)
        if not len(loc):
            continue
        L = N-i
        for e, sel in groups(order(Y[:L, :, loc])):
            ix = loc[sel]
            f, g = F[:i//2+1, :, ix], G[:(i+1)//2, :, ix]
            if e == L:
                # Odd number of remaining slots. Install q padding directly.
                write(F, G, Y, pos, ix, N, np.pad(g, ((L//2+1, 0), (0, 0), (0, 0))),
                      np.pad(f, ((L//2, 0), (0, 0), (0, 0))), Y[:0, :, ix])
                log(stats, i, -1, -1, len(ix))
                continue
            h = 2*e+1
            assert h <= L
            t = Y[:L, :, ix]
            product_shear(t, f, g, 0, True)
            d = inv(prod(square(f, e+1), t[e:h], e+1), e+1)
            a, c = column(f, g, i, e, d)
            # Ordinary path reads one digit only. Resolve longer runs and stops
            # from the Y1 expansion, never from supplied support or tape labels.
            J = L-h
            runs = zero(len(ix))
            if J:
                at_zero = np.flatnonzero(~second_window(t, f, a, e, 1)[0].any(0))
                if len(at_zero):
                    runs[at_zero] = order(second_window(t[:, :, at_zero], f[:, :, at_zero],
                                                         a[:, :, at_zero], e, J))
            for z, lanes in groups(runs):
                ids = ix[lanes]
                w, ff = t[:, :, lanes], f[:, :, lanes]
                aa, cc = a[:, :, lanes], c[:, :, lanes]
                if z == J:
                    # Singleton at odd final active degree.
                    r, u, v, b = h, aa, cc, None
                    log(stats, i, e, -1, len(ids))
                else:
                    r = h+2*z+1
                    assert r <= L
                    head = second_window(w, ff, aa, e, 2*z+1)[z:]
                    b = inv(prod(square(aa, z+1), head, z+1), z+1)
                    u, v = column(aa, cc, i+h, z, b)
                    log(stats, i, e, z, len(ids))
                transport(w, ff, u, v, r, e, z, b, False)
                if z == J:
                    assert not w[r:].any()
                    a0 = J//2
                    if J:
                        log(stats, i+r, -1, -1, len(ids))
                    u = np.pad(u, ((a0, 0), (0, 0), (0, 0)))
                    v = np.pad(v, ((a0, 0), (0, 0), (0, 0)))
                    write(F, G, Y, pos, ids, N, u, v, w[:0])
                else:
                    write(F, G, Y, pos, ids, i+r, u, v, w[r:])
    assert np.all(pos == N) and not Y.any()
    return B.q_unpack_words(F[:18], 36), B.q_unpack_words(G, 35), stats


def restore(A, D):
    n = A.shape[-1]
    F, G, Y = empty(n)
    F[:18] = B.q_pack_words(A, 18)
    G[:] = B.q_pack_words(D, 18)
    u, v = order(F), order(G)
    pad = 2*np.minimum(u, v)+(u > v).astype(Z)
    assert np.all(pad <= N)
    pos, stats = N-pad, Counter()
    for p, ix in groups(pad):
        if not p:
            continue
        i = N-p
        log(stats, i, -1, -1, len(ix))
        a = p//2
        f, g = (G[a:, :, ix], F[a+1:18, :, ix]) if p & 1 else (F[a:18, :, ix], G[a:, :, ix])
        write(F, G, Y, pos, ix, i, f, g, Y[:0, :, ix])
    for j in range(N, 0, -1):
        loc = np.flatnonzero(pos == j)
        if not len(loc):
            continue
        for last, sel in groups(order(G[:(j+1)//2, :, loc])):
            ix = loc[sel]
            U, V = F[:j//2+1, :, ix], G[:(j+1)//2, :, ix]
            a, c, d = uncolumn(U, V, j, last)
            # Every pair has even length. Exactly one isolated block is
            # peeled first iff the unpadded terminal degree is odd.
            labels = np.full(len(ix), -1, Z) if j & 1 else order(c)
            for prior, lanes in groups(labels):
                ids = ix[lanes]
                u, v = U[:, :, lanes], V[:, :, lanes]
                aa, cc = a[:, :, lanes], c[:, :, lanes]
                if prior < 0:
                    e, z, b, f, g = last, -1, None, aa, cc
                    r = 2*e+1
                else:
                    e, z, b = prior, last, d[:, :, lanes]
                    f, g, _ = uncolumn(aa, cc, j-2*z-1, e)
                    r = 2*(e+z+1)
                i = j-r
                log(stats, i, e, z, len(ids))
                t = np.concatenate((prefix(f, u, r, e, b), Y[:N-j, :, ids]))
                transport(t, f, u, v, r, e, z, b, True)
                product_shear(t, f, g, 0, False)
                assert np.all(order(t) == e)
                write(F, G, Y, pos, ids, i, f, g, t)
    F[0, 0] ^= 1
    assert not F.any() and not G.any() and not pos.any()
    return Y, stats


def event_dict(stats):
    out = Counter()
    for (i, e, z), count in stats.items():
        out[f'{i}/{e if e >= 0 else N-i}'] += count
        if z >= 0:
            out[f'{i+2*e+1}/{z}'] += count
    return dict(out)


def word_case(data, ref, lin, back):
    checks = {k: hashlib.sha256() for k in ('original', 'FG', 'restored')}
    stats = Counter()
    for pos in range(0, len(data), 2048):
        raw = data[pos:pos+2048].T.astype(Z)
        H = B.linear_mat(lin, raw[::-1]).reshape(N, 2, -1)
        f, g, history = paired(H)
        recovered, replay = restore(f, g)
        assert replay == history
        eq(H, recovered)
        fresh = B.linear_mat(back, recovered.reshape(70, -1))[::-1]
        eq(raw, fresh)
        for key, x in zip(checks, (raw, np.vstack((f, g)), fresh), strict=True):
            checks[key].update(m.j.canonical_bytes(x))
        stats.update(history)
    hashes = {k: p.hexdigest() for k, p in checks.items()}
    assert hashes['original'] == hashes['restored']
    if ref is not None:
        assert len(data) == ref['rows']
        assert all(hashes[k] == ref['hashes'][k] for k in hashes)
        assert event_dict(stats) == ref['events']
    return dict(rows=len(data), hashes=hashes, matched_reference=ref is not None,
                paired=sum(n for (i,e,z),n in stats.items() if z >= 0),
                nonordinary_pairs=sum(n for (i,e,z),n in stats.items() if z >= 0 and e+z),
                singletons=sum(n for (i,e,z),n in stats.items() if e >= 0 and z == -1),
                blocks={f'{i}/{e}/{z}':n for (i,e,z),n in sorted(stats.items()) if e >= 0},
                failed_values=0, failed_return=0)


# --- Reversible front pair. Only the registers are used to choose controls. ---
g, pt = B.g, B.pt
add, product12, pay12 = B.add, B.xorprod, pt.payprod
sqrt_words = one.sqrt_words
M = B.r16.M


def copy_bill(s, marks, w):
    for dst, src in zip(marks, w, strict=True):
        s.pay_z(dst, src)


def pay_piece(s, marks, left, right, terms):
    for x, y, vector in terms:
        a, b = [left[j] for j in g.bits(x)], [right[j] for j in g.bits(y)]
        for col in (a, b):
            for bit in col[1:]:
                s.cx(bit, col[0])
        for i in g.bits(vector):
            s.pay_cz(marks[i], a[0], b[0])
        for col in (b, a):
            for bit in reversed(col[1:]):
                s.cx(bit, col[0])
    s.settle(marks)


def control_cubic(s, a, b):
    # C = a q + a^2 b. Use a0 itself as C2. Three fresh words suffice.
    c0, c1, c3 = [s.alloc(12) for _ in range(3)]
    def include_linear():
        B.axpy(s, a[0], c0, 2048)
        add(s, a[0], c1)
        B.axpy(s, a[1], c1, 2048)
        add(s, a[1], c3)
    include_linear()
    sqrt_words(s, a, True)
    for x, y, w in ((a[0], b[0], c0), (a[0], b[1], c1), (a[1], b[1], c3)):
        product12(s, x, y, w)
    sqrt_words(s, a)
    def toggle2():
        add(s, a[1], a[0])
        sqrt_words(s, [a[1]], True)
        product12(s, a[1], b[0], a[0])
        sqrt_words(s, [a[1]])
    toggle2()
    def close():
        toggle2()
        include_linear()
        sqrt_words(s, a, True)
        for x, y, w in ((a[0], b[0], c0), (a[0], b[1], c1), (a[1], b[1], c3)):
            debt = s.hmr(w)
            pay12(s, x, y, debt)
            s.settle(debt)
        sqrt_words(s, a)
    return [c0, c1, a[0], c3], close


@cache
def stripe(count, ndigits):
    # For T=X^2, q(X)^2=T^2+T+kappa^2. The two rows of the cubic
    # are linear in T. A packet of m source digits uses 2m+1 points.
    n = 2*count+1
    assert ndigits in (2*count, 2*count+1)
    evals = np.arange(n, dtype=Z)
    vand = np.ones((n, n), Z)
    for i in range(1, n):
        vand[:, i] = m.mul(vand[:, i-1], evals)
    rec = B.gauss(vand)
    basis = B.by_q(np.eye(2*n, dtype=Z))[:2*ndigits]
    powers = m.sq(evals) ^ evals ^ m.sq(np.array([2048], Z))
    lin = np.ones((2*count, n), Z)
    lin[1] = evals
    for j in range(2, 2*count):
        lin[j] = m.mul(lin[j-2], powers)
    plans = []
    for r in range(2):
        to_q = B.linear_mat(basis[:, r::2], rec)
        for k in range(n):
            col = tuple(map(int, to_q[:, k]))
            if any(col):
                plans.append((r, k, tuple(map(int, lin[:, k])), col))
    # Every coefficient-by-source basis product, including the truncated top.
    for i in range(4):
        for j in range(2*count):
            sample = zero(2*count, 1)
            sample[j] = 1
            qsample = B.from_q(sample)
            want = zero(2*n, 1)
            want[i:i+2*len(qsample):2, 0] = m.sq(qsample[:, 0])
            want = B.by_q(want)[:2*ndigits, 0]
            got = zero(2*ndigits)
            for r, k, row, col in plans:
                if i % 2 == r:
                    got ^= m.mul(m.mul(Z(row[j]), Z(k if i >= 2 else 1)), np.array(col, Z))
            eq(got, want)
    return plans


@cache
def packets(at=2):
    if at == 18:
        return 0, ()
    # Interval [at,end) targets [2at-1,2end). Enumerate all aligned
    # disjoint schedules in this family, charging the truncated last row.
    def candidate(end):
        used, rest = packets(end)
        digits = min(35, 2*end)-(2*at-1)
        return used + 2*(2*(end-at)+1), ((at, end),)+rest
    return min(candidate(end) for end in range(at+1, min(18, 2*at-1)+1))


def body(s, a, b, w, undo, grouped):
    # The low H1 digit is no longer present. Its contribution is a different
    # part of the complete gate (see border), not a free correction here.
    start = s.t_count()
    cubic, close = control_cubic(s, a, b)
    built = s.t_count()-start
    if grouped:
        blocks = packets()[1]
        for lo, end in (blocks if undo else reversed(blocks)):
            src = w[2*lo:2*end]
            dst = w[2*(2*lo-1):min(70, 4*end)]
            assert set(sum(src, [])).isdisjoint(sum(dst, []))
            sqrt_words(s, src, True)
            for r, k, row, col in stripe(end-lo, len(dst)//2):
                x, stop_x = B.hold(s, cubic[r::2], (1, k))
                y, stop_y = B.hold(s, src, row)
                B.ag.spread(s, x, y, dst, col)
                stop_y()
                stop_x()
            sqrt_words(s, src)
    else:
        # Same cubic and same port. Use the R27 full and truncated tensors
        # on C mod q and C div q, digit by digit, ordered by dependency.
        B.split(s, cubic)
        js = range(2, 18)
        for j in (js if undo else reversed(js)):
            for r in range(2):
                low = 2*j-1+r
                s.emit_bipartite(B.both(cubic[2*r:2*r+2]), B.both(w[2*j:2*j+2]),
                                 sum(w[2*low:2*low+4], []), one.net(low+1 < N))
        B.split(s, cubic, True)
    merged = s.t_count()-start-built
    close()
    controls = s.t_count()-start-merged
    assert controls == 210 and merged == (packets()[0]*42 if grouped else 31*154+99)
    return dict(control_T=controls, tensor_T=merged)


def flat(arr):
    return arr.reshape(-1, arr.shape[-1])


def high_oracle(H, a, b):
    # Independent evaluation using the original two diagonal squares.
    p = H.copy()
    p[:2] = 0
    xx = prod(p, p, 36)
    direct = prod(a[None], xx, 35)
    diag = prod(b[None], prod(a[None], prod(a[None], xx, 36), 36), 36)
    tail = H[2:] ^ direct[2:] ^ diag[3:]
    return np.vstack((a, b, flat(tail)))


def registers():
    return [list(range(12*j, 12*j+12)) for j in range(70)]


def settle_test(s, before, forward, phase, after, data_bits):
    mid, fwd_ops, fwd_T, pending = forward
    rec = B.ag.measurement(s, before, phase, fwd_ops, mid, s.n, fwd_T, s.t_count()-fwd_T, after)
    assert not s.hmr_targets and not s.hmr_paid
    assert s.live == data_bits and s.peak <= 880
    rec.update(total_T=s.t_count(), pending_at_phase=pending, pending_at_exit=0,
               failed_returns=0, failed_signs=0)
    return rec


def high_test(src, dst, n, grouped):
    s = g.ExactGateSim(src[:], n, 40, 840)
    before = s.v.copy()
    w = registers()
    ctl = body(s, w[:2], w[2:4], w, False, grouped)
    assert s.live == 840 and not any(s.v[z] for z in s.spare)
    assert [s.v[z] for z in sum(w, [])] == dst
    saved_forward = s.next_mid, s.ops.copy(), s.t_count(), len(s.hmr_targets)
    phase = B.ag.phase_probe(s, 840)
    after = s.ops.copy()
    assert body(s, w[:2], w[2:4], w, True, grouped) == ctl
    rec = settle_test(s, before, saved_forward, phase, after, 840)
    rec['per_direction'] = ctl
    return rec


def repay_mul(s, debt, x, y):
    pay12(s, x, y, debt)
    s.settle(debt)


def inv_hold(s, digit, keep):
    """Ordinary 24-bit reciprocal with zero extension. Leaves 'keep'
    old words on ancillas. HMR for other words is paid on a later visit.
    """
    assert keep in (0, 1, 2)
    n = pt.norm(s, digit)
    p = one.make(s, n, False)
    pt.norm(s, digit, n)
    old, bill = [], []
    for i, x in enumerate(digit):
        y = s.alloc(12)
        product12(s, p, x, y)
        s.swap(x, y)
        if i >= 2-keep:
            old.append(y)
        else:
            bill.extend(s.hmr(y))
    add(s, digit[1], digit[0])
    pt.norm(s, digit, p)
    return old, bill


def inv_last(s, digit, change=None):
    """Last inverse is closed locally. Optionally add the h0 carry to z."""
    n = pt.norm(s, digit)
    p = one.make(s, n, False)
    if change is not None:
        t = s.alloc(12)
        product12(s, p, digit[1], t)
        one.border(s, digit, change, t)
        repay_mul(s, s.hmr(t), p, digit[1])
    for x in digit:
        one.scale(s, n, p, x, True)
    add(s, digit[1], digit[0])
    one.clear(s, p, n, False)
    pt.norm(s, digit, p)


def change_square(s, a, z):
    """z <- a^2 z modulo q. The overwritten z is a deferred HMR bill."""
    tmp = s.alloc(24)
    s.emit_bipartite(B.both(z), B.both(a), tmp, one.net(False))
    s.swap(tmp, B.both(z))
    return s.hmr(tmp)


@cache
def square_ops():
    return g.cx_ops_for_rows(g.rows_from_cols([g.mul24(1 << i, 1 << i) for i in range(24)]))


def remove_square(s, a, x):
    ops = square_ops()
    s.apply_linear(B.both(a), ops)
    old = B.mul_digit(s, a, x, True)
    pt.narrow(s, a, [(x, (old[:12], old[12:]), False, True)], False)
    s.apply_linear(B.both(a), ops[::-1])


def front(s, w):
    a, d = w[:2], w[2:4]
    # A=H0, t=A_1, a=inv(A). z=H1+conj(a)t^2, x=a^2 z, b=inv(x).
    (t,), first = inv_hold(s, a, 1)
    one.border(s, a, d, t)
    first.extend(s.hmr(t))
    old_z = change_square(s, a, d)
    _, old_x = inv_hold(s, d, 0)
    return first, old_z, old_x, None


def last(s, w, bill):
    a, b = w[:2], w[2:4]
    initial, old_z, old_x, old_v = bill
    inv_last(s, b)
    if old_x:
        pt.pay(s, old_x, B.both(b))
    remove_square(s, a, b)
    pt.pay(s, old_z, B.both(b))
    # v=a1*h11, h11=z1+a1*t^2. Repay v while a and h11 are both live.
    n = pt.norm(s, a)
    p = one.make(s, n, False)
    t = s.alloc(12)
    product12(s, p, a[1], t)
    one.border(s, a, b, t)
    repay_mul(s, s.hmr(t), p, a[1])
    repay_mul(s, old_v, a[1], b[1])
    for x in a:
        one.scale(s, n, p, x, True)
    add(s, a[1], a[0])
    one.clear(s, p, n, False)
    pt.norm(s, a, p)
    pt.pay(s, initial, B.both(a))


def border(s, w, previous):
    """Toggle the missing j=1 part of C H1^2 / q on H2,H3.
    a,b are exposed at *both* ends. No pre-delivered H1, u1 or v.
    """
    a, b = w[:2], w[2:4]
    initial, old_z, old_x, old_v = previous
    # Return to A=1/a and x=1/b. Retain the old b just long enough for H2.
    _, debt_a = inv_hold(s, a, 0)
    pt.pay(s, initial, B.both(a))
    raw_b, _ = inv_hold(s, b, 2)
    if old_x:
        pt.pay(s, old_x, B.both(b))
    # coefficient of X in u = A x = (ab)^-1 mod q.
    u = s.alloc(12)
    add(s, b[1], b[0])
    product12(s, a[0], b[1], u)
    product12(s, a[1], b[0], u)
    one.border(s, raw_b, w[4:6], u)
    marks = s.hmr(u)
    pay12(s, a[0], b[1], marks)
    pay12(s, a[1], b[0], marks)
    s.settle(marks)
    add(s, b[1], b[0])
    debt_b = s.hmr(B.both(raw_b))
    debt_x = change_square(s, a, b)
    pt.pay(s, old_z, B.both(b))
    (t,), debt_A = inv_hold(s, a, 1)
    pt.pay(s, debt_a, B.both(a))
    one.border(s, a, b, t)
    # a H1^2 reaches H2,H3. At this point b's two wires carry H1.
    s.emit_bipartite(B.both(a), B.both(b), sum(w[4:8], []), one.net(True))
    if old_v is not None:
        repay_mul(s, old_v, a[1], b[1])
    v = s.alloc(12)
    product12(s, a[1], b[1], v)
    one.border(s, a, b, t)
    debt_A.extend(s.hmr(t))
    debt_z = change_square(s, a, b)
    pt.pay(s, debt_x, B.both(b))
    # v lives across the last reciprocal. The R23 narrow form needs only
    # 24 more wires and settles every sign of its norm tower locally.
    B.inv24_inplace(s, b)
    pt.pay(s, debt_b, B.both(b))
    sqrt_words(s, [v], True)
    for r in range(2):
        product12(s, b[r], v, w[6+r])
    sqrt_words(s, [v])
    # The narrow reciprocal erased x locally. The next visit does not owe x.
    return debt_A, debt_z, [], s.hmr(v)


def circuit(raw, expect, n, lin, grouped):
    s = g.ExactGateSim(raw[:], n, 40, 840)
    before = s.v.copy()
    w = registers()[::-1]
    measured = {}
    def part(label, step, *args):
        t = s.t_count()
        result = step(s, *args)
        measured[label] = s.t_count()-t
        return result
    B.apply_linear_matrix(s, lin, w)
    assert s.t_count() == 0
    due = part('front', front, w)
    a, b = w[:2], w[2:4]
    part('upper', body, a, b, w, False, grouped)
    due = part('border', border, w, due)
    unit = s.alloc(12)
    s.x(unit[0])
    debt = part('advance', B.advance_fg, b, a, [unit])
    wires = b+[unit]+a+w[4:]
    assert s.live == 852 and not any(s.v[z] for z in s.spare)
    assert [s.v[z] for z in sum(wires, [])] == expect
    saved_forward = s.next_mid, s.ops.copy(), s.t_count(), len(s.hmr_targets)
    # Probe every seventh wire in logical order, including the physically
    # allocated fifth word of the output prefix.
    phase = 0
    for bit in sum(wires, [])[2::7]:
        s.z_ext(bit, s.one)
        phase ^= s.v[bit]
    after = s.ops.copy()
    part('retreat', B.retreat_fg, b, a, [unit], debt)
    s.x(unit[0])
    s.release(unit)
    due = part('border_inverse', border, w, due)
    part('upper_inverse', body, a, b, w, True, grouped)
    part('last', last, w, due)
    B.apply_linear_matrix(s, lin, w, True)
    rec = settle_test(s, before, saved_forward, phase, after, 840)
    assert sum(measured.values()) == rec['total_T']
    rec.update(parts_T=measured, initial_Q=840, phase_Q=852)
    return rec


def gate_fixture(lin, smoke):
    # Reference inputs are never passed to the gate selector. All supplied
    # cohorts use the identical fixed gate path. Count the unsupported jumps.
    packs = [[0]*n for n in (840, 852, 840, 840)]
    hashes = [hashlib.sha256() for _ in packs]
    n, cases = 0, {}
    for name, data in m.cohorts(smoke):
        ct = Counter()
        for start in range(0, len(data), 2048):
            raw = data[start:start+2048].T.astype(Z)
            count = raw.shape[1]
            H = B.linear_mat(lin, raw[::-1]).reshape(N, 2, count)
            # Direct R13 residual pair and two separate squarings.
            a = m.qinv(H[0], True)
            u1 = prod(a[None], H, N)
            u1[0, 0] ^= 1
            u1 = u1[1:]
            b = m.qinv(m.qmul(a, u1[0])[0], True)
            y1 = H ^ prod(a[None], prod(H, H, N), N)
            assert not y1[0].any()
            y2 = y1[1:] ^ prod(b[None], prod(u1, u1, N-1), N-1)
            assert not y2[0].any()
            # If H0 is zero, the physical port assumes H1=0 as well.
            assert not H[1, :, ~H[0].any(0)].any()
            e, z = order(H), order(y1[1:])
            simple = (e == 0) & (z == 0)
            stop = (e == N) | ((e == 0) & (z == N-1))
            long_first = (e > 0) & (e < N)
            long_next = (e == 0) & (z > 0) & (z < N-1)
            assert np.all(simple | stop | long_first | long_next)
            ct.update(rows=count, two_active=int(simple.sum()), idle=int(stop.sum()),
                      jump_first=int(long_first.sum()), jump_second=int(long_next.sum()))
            if simple.any():
                un = H[:N-1, :, simple] ^ prod(b[None, :, simple], u1[:, :, simple], N-1)
                assert not un[0].any()
                eq(y2[1:, :, simple], prod(un[1:], u1[:, :, simple], N-2))
            assert not y2[:, :, stop].any()
            F2 = np.stack((m.mul(a[0], b[0]) ^ 2048, m.mul(a[0], b[1]) ^ m.mul(a[1], b[0]) ^ 1,
                           m.mul(a[1], b[1]) ^ 1))
            full = np.vstack((F2, a, flat(y2[1:])))
            spine_input = np.vstack((a, b, flat(H[2:])))
            spine_output = high_oracle(H, a, b)
            for reg, sig, words in zip(packs, hashes, (raw, full, spine_input, spine_output), strict=True):
                sig.update(m.j.canonical_bytes(words))
                for k, bits in enumerate(B.pack(words)):
                    reg[k] |= bits << n
            n += count
        cases[name] = dict(ct)
    sign = {k: v.hexdigest() for k,v in zip(('raw','F2_G2_Y2','body_input','body_output'), hashes)}
    return packs, n, cases, sign


def physical(lin, smoke):
    (raw, full, inp, out), n, cases, hashes = gate_fixture(lin, smoke)
    nonordinary = sum(c['jump_first']+c['jump_second'] for c in cases.values())
    if not smoke:
        assert n == 103737 and nonordinary == 84 and cases['weighted']['two_active'] == 102400
        assert hashes['raw'] == saved('product')['raw_sha']
    print('FIXTURE', n, nonordinary, 'jumps', flush=True)
    records = {}
    for grouped in (True, False):
        name = 'packets' if grouped else 'digits'
        high = high_test(inp, out, n, grouped)
        print('BODY', name, high['total_T'], high['peak_Q'], flush=True)
        both = circuit(raw, full, n, lin, grouped)
        print('FRONT', name, both['total_T'], both['peak_Q'], both['parts_T'], flush=True)
        records[name] = dict(body=high, front=both)
    delta = records['digits']['front']['total_T']-records['packets']['front']['total_T']
    assert delta == records['digits']['body']['total_T']-records['packets']['body']['total_T']
    return dict(rows=n, cohorts=cases, hashes=hashes, valid_simple_or_idle=n-nonordinary,
                algebraic_extension_only=nonordinary, block=[0,2],
                local_difference_T=delta, packets_lo_end=packets()[1],
                basis_products=sum(4*2*(b-a) for a,b in packets()[1]), tests=records,
                body_port='(a,b,H[2:]) to (a,b,H[2:] + high part from H[2:] only)',
                front_port='70 raw moments to F2,G2,Y2 (ordinary or terminal idle) and back',
                phase='Fixed linear probe. Every individual HMR coefficient checked across all rows.')


def references():
    spine = saved('spine')
    first = saved('first')['physical']
    p = spine['cuts']['1']
    tag = lambda r: r['forward_T']+r['return_T']
    assert tag(first) == 5756 and tag(p) == 3172
    assert spine['isolated_total_T'] == 110764
    return dict(first_T=tag(first), spine_cut1_T=tag(p), spine_34_cuts_T=spine['isolated_total_T'],
                spine_34_high_T=spine['high_total_T'], incomplete_first_plus_cut1_T=tag(first)+tag(p),
                incomplete_first_plus_spine_T=tag(first)+spine['isolated_total_T'],
                note='R27 cut 1 assumes a supplied next pivot and U1 low. The sums are not full circuits.')


def write_json(path, data):
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n'
    path.write_text(text, encoding='utf-8', newline='\n')
    return hashlib.sha256(text.encode()).hexdigest()


def main(smoke=False):
    _, lin, back = B.h_matrices()
    print("BEGIN max_pair", flush=True)
    gates = physical(lin, smoke)
    if smoke:
        return
    ref = saved('product')
    cohorts = {}
    for name, data in m.cohorts(False):
        cohorts[name] = word_case(data, ref['cohorts'][name], lin, back)
        print('PAIRED', name, len(data), cohorts[name]['paired'], flush=True)
    counts = {key:sum(c[key] for c in cohorts.values())
              for key in ('rows', 'paired', 'nonordinary_pairs', 'singletons')}
    assert counts['rows'] == 103737
    word = dict(**counts, cohorts=cohorts, failed_values=0, failed_return=0,
                data_words=71, equality='All raw, recovered and terminal FG hashes and all R27 event histograms.')
    evidence = dict(license='Apache-2.0', paired_word=word, physical=gates, reference=references(),
                    sources={k:sha(ROUND/'chair'/(k+'.py')) for k in ('product', 'first', 'spine')})
    limits = dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
                  official_run=False, upload=False,
                  missing=['Coherent nonordinary jumps and conditional routing.',
                           'Interior qFG and F2G2 shears, reciprocal b/F^2 and pivot production on wires.',
                           'Terminal involution, full phase scan, integration and qualification.'])
    proof = write_json(HERE/'receipt.json', dict(VERIFIED=evidence, PROJECTED=limits))
    front_test = gates['tests']['packets']['front']
    hand = dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
                check_sha256=sha(HERE/'check.py'), receipt_sha256=proof,
                scope='Two adjacent odd blocks on words. Isolated initial simple pair on gates.',
                block_identity='q^(2r-1) Y2 = q^(r-1) T + F2 G2 T^2 + q^(2e+z) b/F^2, T=U/F',
                word=counts, physical_rows=gates['rows'], actual_pair_or_idle=gates['valid_simple_or_idle'],
                jumps_word_only=gates['algebraic_extension_only'],
                front_T=front_test['total_T'], peak_Q=front_test['peak_Q'],
                sign_lane_pairs=front_test['sign_lane_pairs'],
                matched_local_difference_T=gates['local_difference_T'],
                incomplete_first_plus_cut1_T=evidence['reference']['incomplete_first_plus_cut1_T'],
                missing=limits['missing'])
    write_json(HERE/'handoff.json', hand)
    print('VERIFIED', proof, counts, flush=True)


if __name__ == '__main__':
    main()
