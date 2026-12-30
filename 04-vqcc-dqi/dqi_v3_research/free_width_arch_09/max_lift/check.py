# SPDX-License-Identifier: Apache-2.0
r"""VQCC DQI, one achieved cut followed by a two-degree port.
Run here only as python -I -B ..\guard.py check.py.
New gate schedule. Imports of Apache-2.0 arithmetic, exact bit-plane simulator,
word recurrence and ordinary row primitives are read-only.
"""
from pathlib import Path
import collections
import json
import sys
lab = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(lab / 'free_width_arch_08' / 'chair'))
import jump2 as j
from units import core
from padded import g, pack, wire_layout, unpack, make, clear
from pivot import add, xorprod
from unit import mask
from pair import cadd, cswap
from chart import vdm, hold, powrow
from remask import predicate

np, ag = j.np, j.ag
HERE = Path(__file__).resolve().parent
C = 852
WORDS, LAYOUT = wire_layout()


def flag0(s, word):
    for x in word:
        s.x(x)
    a = word[0]
    stack = []
    for b in word[1:]:
        t = s.alloc(1)
        s.ccx(a, b, t)
        stack.append((a, b, t))
        a = t

    def close():
        for l, r, u in reversed(stack):
            m = s.hmr(u)
            s.pay_cz(m[0], l, r)
            s.settle(m)
        for x in word:
            s.x(x)

    return a, close


def jump_flag(s, e, f):
    # C ^= [e == 0 and f != 0].
    a, da = flag0(s, e)
    b, db = flag0(s, f)
    s.x(b)
    s.ccx(a, b, C)
    s.x(b)
    db()
    da()


def rotate(s, regs, back):
    edges = list(zip(regs, regs[1:]))
    for x, y in (edges[::-1] if back else edges):
        cswap(s, C, x, y)


def pivot3(s, a, head, back, rotated):
    """p -> 1/p, q -> q/p², r -> r/p²+p(q/p²)²+[rotated]*a on J.
    p=q=0 is the halted input. No inverse of a zero scalar is required.
    """
    p, q, r, _ = head
    t = make(s, p, False)
    # P = original pivot, U = its reciprocal, available simultaneously.
    P, U = (t, p) if back else (p, t)

    def second():
        b = s.alloc(12)
        ag.times_square(s, P if back else U, q, b)
        s.swap(q, b)
        core.pay(s, s.hmr(b), U if back else P, q, True)

    def third():
        if back:
            if rotated:
                cadd(s, C, a, r)
            v, off = mask(s, C, P)
            ag.times_square(s, q, v, r)
            off()
            debt = core.masked_move(s, r, P, True)
            v, off = mask(s, C, U)
            core.pay(s, debt, v, r, True)
            off()
        else:
            debt = core.masked_move(s, r, U, True)
            v, off = mask(s, C, P)
            core.pay(s, debt, v, r, True)
            ag.times_square(s, q, v, r)
            off()
            if rotated:
                cadd(s, C, a, r)

    if back:
        third()
        second()
    else:
        second()
        third()
    s.swap(p, t)
    clear(s, p, t, False)


def header(s, a, head, back, rotated):
    if not back:
        jump_flag(s, *head[:2])
        rotate(s, head, False)
    else:
        rotate(s, head[:3], True)
    pivot3(s, a, head, back, rotated)
    if back:
        rotate(s, head, True)
        jump_flag(s, *head[:2])
    else:
        rotate(s, head[:3], False)


def close_header(s, head, back):
    # On N, park raw E2 on f to distinguish J by (e==0,w!=0).
    e, f, w, z = head
    if not back:
        cswap(s, C, e, z)
    b, drop = flag0(s, e)

    def convert():
        # J xor [unitary first row] = 1 xor ([e==0] and [w==0]).
        q, finish = flag0(s, w)
        s.ccx(b, q, C)
        s.x(C)
        finish()

    if back:
        convert()
    s.cx(C, b)
    cswap(s, b, f, w)
    s.cx(C, b)
    if not back:
        convert()
    drop()
    if back:
        cswap(s, C, e, z)


def add_old_convention(s, b, dst, clean):
    """Toggle the constant coefficient by [B0=0] on an achieved input.
    Ten wires of the measured data word are borrowed and restored locally.
    """
    assert len(b) == len(clean) == 12
    for bit in b:
        s.x(bit)
    path = []
    l = b[0]
    for x, bit in zip(b[1:-1], clean[:10], strict=True):
        s.ccx(l, x, bit)
        path.append((l, x, bit))
        l = bit
    s.ccx(l, b[-1], dst)
    for l, x, bit in reversed(path):
        m = s.hmr(bit, release=False)
        s.pay_cz(m[0], l, x)
        s.settle(m)
    for bit in b:
        s.x(bit)


def lift(s, A, B, head, u, back, old):
    """One shared length-three shear, u=1/A0.
    Keep B0 until all terms that depend on the input convention are settled.
    """
    e, f, w, _ = head
    h0 = s.alloc(12)
    lead, off = mask(s, C, w)
    xorprod(s, u, lead, h0)
    off()
    xorprod(s, h0, A[1], e)
    xorprod(s, h0, A[2], f)
    h1 = s.alloc(12)
    xorprod(s, u, e, h1)
    core.pay(s, s.hmr(e, release=False), A[0], h1)
    xorprod(s, h1, A[1], f)
    h2 = e
    xorprod(s, u, f, h2)
    if old:
        core.pay(s, s.hmr(f, release=False), A[0], h2)

    def top():
        for h, x in zip((h0, h1, h2), (A[3], A[2], A[1]), strict=True):
            xorprod(s, h, x, B[0])

    if old:
        if back:
            top()
        add_old_convention(s, B[0], h2[0], f)
    # With a canonical input include B0 in the interpolation. Otherwise
    # keep B0 for the two zero tests and process it separately.
    src, dst = A[1+int(old):], B[int(old):]
    n = len(dst) + 2
    mat = vdm(n)
    for i, weights in enumerate(mat[1:], 1):
        l, close_l = hold(s, [h0, h1, h2], powrow(i, 3))
        r, close_r = hold(s, src, powrow(i, n-2))
        ag.spread(s, l, r, dst, weights[2:])
        close_r()
        close_l()
    if old:
        add_old_convention(s, B[0], h2[0], f)
        if not back:
            top()
        xorprod(s, A[0], h2, f)
    core.pay(s, s.hmr(h2, release=False), u, f)
    xorprod(s, h1, A[1], f)
    xorprod(s, A[0], h1, e)
    core.pay(s, s.hmr(h1), u, e)
    # Point zero depends only on h0. Restore one head word together with the tail.
    if old:
        xorprod(s, h0, A[1], e)
    else:
        xorprod(s, h0, A[2], f)
    ag.spread(s, h0, src[0], [f if old else e] + dst, [1] + mat[0][2:])
    lead, off = mask(s, C, w)
    core.pay(s, s.hmr(h0), u, lead)
    off()


def residual(s, A, B, head, u, t, back):
    """Keep 1/A0 and 1/e simultaneously during the ordinary residual update."""
    e, f, w, z = head
    def move_one(x, factor, other, cross=None):
        d = core.masked_move(s, x, factor, cross=cross)
        m, drop = mask(s, C, x)
        core.pay(s, d, other, m)
        if x is w and not back:
            xorprod(s, A[1], m, z)
        drop()

    if back:
        move_one(z, A[0], u)
        move_one(w, A[0], u, (A[1], z))
        core.carry(s, f, B, t, w, z, True)
    # e=t=0 on the bypass. Neither word needs to be parked.
    x, y = (t, e) if back else (e, t)
    core.flip(s, x)
    dw = core.scale_deferred(s, x, w)
    dz = core.scale_deferred(s, x, z)
    core.flip(s, x)
    core.flip(s, y)
    core.pay(s, dw, y, w)
    core.pay(s, dz, y, z)
    core.flip(s, y)
    if not back:
        core.carry(s, f, B, t, w, z, False)
        move_one(w, u, A[0])
        move_one(z, u, A[0])


def change(s, e, w):
    # The e packet stays inv0(e) on BOTH sides of this transition.
    b, db = flag0(s, e)
    d, dd = flag0(s, w)
    s.x(b)
    s.ccx(b, d, C)
    s.x(b)
    dd()
    db()


def second_high(s, src, dst, w, z, inv, t, back, rotated):
    """Adapted from free_width_arch_08/max_hmr/check.py:high (Apache-2.0).
    The inactive second step adds src[1:] instead of leaving dst unchanged.
    Only the constant coefficient changes. No controlled bank exchange.
    """
    l = s.alloc(12)
    xorprod(s, inv, w, l)
    if back:
        add(s, w, t)
    debt = s.hmr(w, release=False)
    core.pay12(s, src[0], l, debt)
    if back:
        s.x(C)
        for bit, other in zip(debt, t, strict=True):
            s.pay_cz(bit, C, other)
        s.x(C)
    s.settle(debt)
    xorprod(s, l, src[1], z)
    # On single-unit exits inv!=0 but t holds the zero leading residual.
    # L=0 there. Park raw z in t to make M=0 with an unchanged inv.
    # On jumps or full halts inv=0 and the exchange cancels as well.
    core.pa.on_bypass(s, z, t)
    xorprod(s, inv, z, w)
    if rotated:
        core.flip(s, w)
    point0 = core.interpolate(s, l, w, src, dst)
    if rotated:
        core.flip(s, w)
    core.pay(s, s.hmr(w, release=False), inv, z)
    core.pa.on_bypass(s, z, t)
    ag.spread(s, l, src[1], [z] + dst, point0)
    xorprod(s, src[0], l, w)
    core.pay(s, s.hmr(l), inv, w)
    if back:
        add(s, w, t)


def second(s, A, B, head, inv, back, rotated):
    e, f, w, z = head
    t = core.reciprocal(s, w)
    if not back:
        debt = core.masked_move(s, z, t, True)
        s.swap(w, t)
    second_high(s, [e, f] + B, A, w, z, inv, t, back, rotated)
    if back:
        core.pay(s, core.masked_move(s, z, t, True), w, z, True)
        s.swap(w, t)
    else:
        core.pa.on_bypass(s, w, t)
        core.pay(s, debt, t, z, True)
    core.reciprocal(s, w, t)


def canonical_exchange(s, A, B, f):
    # Alternative canonical boundary: exchange the two banks on !C2.
    s.x(C)
    for x, y in zip(A, [f] + B, strict=True):
        cswap(s, C, x, y)
    s.x(C)


def gates(s, k, back, persist):
    # No flags, sample values, syndrome or branch information supplied.
    A, B, E = LAYOUT[k]
    head = E[:4]
    old = persist and k == K+2
    rotated = persist and k == K
    bills = {}

    def bill(label, op, *args):
        start = s.t_count()
        result = op(s, *args)
        bills[label] = s.t_count() - start
        return result

    e, _, w, _ = head
    if back:
        bill('selector', predicate, e, w, C)
        t = bill('open_e', make, e, False)
        if not rotated:
            bill('exchange', canonical_exchange, A, B, head[1])
        bill('second', second, A, B, head, t, True, rotated)
        bill('change_control', change, e, w)
    else:
        bill('pivot3', header, A[0], head, False, rotated)
    u = bill('reciprocal', make, A[0], False)
    if back:
        bill('residual', residual, A, B, head, u, t, True)
        bill('close_e', clear, e, t, False)
        bill('markers', close_header, head, True)
    bill('lift', lift, A, B, head, u, back, old)
    if not back:
        bill('markers', close_header, head, False)
        t = bill('open_e', make, e, False)
        bill('residual', residual, A, B, head, u, t, False)
    bill('clear', clear, A[0], u, False)
    if back:
        bill('pivot3', header, A[0], head, True, rotated)
    else:
        bill('change_control', change, e, w)
        bill('second', second, A, B, head, t, False, rotated)
        if not rotated:
            bill('exchange', canonical_exchange, A, B, head[1])
        bill('close_e', clear, e, t, False)
        bill('selector', predicate, e, w, C)
    assert s.live == 853 and not s.v[C] and not s.hmr_targets and not s.hmr_paid
    assert s.hmr_checked_lanes == s.next_mid * s.n
    s.check_clean()
    return bills

# Independent harness. No word reference function is called from gates().
FAIL, ONE, JUMP, TWO = range(4)
TAGS = ('halt', 'one', 'jump2', 'two_units')
K = 23


def code(A, B):
    b = B.copy()
    b[1:] ^= A[2:] * (B[0] == 0)
    return b


def ports(k):
    return [word[0] // 12 for group in LAYOUT[k][:2] for word in group]


def word_pair(k, A, B, E):
    """Reference from the ordinary one-step recurrence and its actual inverse.
    Return physical row order and, if present, the next four projected words.
    """
    assert A[0].all() and len(E) in (4, 8)
    n = len(A[0])
    pairs = j.blank(2*k+5, n)
    canonical = j.blank(2*k+5, n)
    extra = j.blank(len(E)-4, n)
    tag = np.where(E[0] != 0, np.where(j.delta(A, B, E)[1] != 0, TWO, ONE),
                   np.where(E[1] != 0, JUMP, FAIL))
    for label, ix in j.groups(tag):
        a, b, e = A[:, ix], B[:, ix], E[:, ix]
        d, q, v = a, b, e
        steps = ((), (1,), (2,), (1, 1))[label]
        for h in steps:
            d, q, v = ag.forward(d, q, v, h)
        x, y, t = d, q, v
        for h in reversed(steps):
            x, y, t = ag.backward(x, y, t, h)
        j.eq(x, a)
        j.eq(y, b)
        j.eq(t, e)
        if label >= JUMP:
            # jump2 uses reciprocal rescaling. This circuit stays canonical.
            ds, qs, _ = j.forward(a, b, e[:4])
            factor = j.mul(a[0], j.I[e[1]]) if label == JUMP else j.sq(j.I[e[0]])
            j.eq(ds, j.mul(factor, d))
            j.eq(q, j.mul(factor, qs))
            pairs[:, ix] = np.vstack((d, code(d, q)))
            canonical[:, ix] = np.vstack((d, q))
            extra[:, ix] = v
        elif label == ONE:
            assert not v[0].any()
            pairs[:, ix] = np.vstack((v[:2], q ^ d[1:], d))
            canonical[:, ix] = np.vstack((v[:2], d[1:], d[0], q))
        else:
            assert not e[:2].any()
            row = np.vstack((e[2:3], b))
            pairs[:, ix] = np.vstack((e[0], e[3], a ^ row, e[1], row))
            canonical[:, ix] = np.vstack((e[0], e[3], row, e[1], a))
    j.eq(tag, np.where(pairs[0] != 0, np.where(pairs[k+3] != 0, TWO, JUMP),
                       np.where(pairs[k+3] != 0, ONE, FAIL)))
    j.eq(tag, np.where(canonical[0] != 0, np.where(canonical[k+3] != 0, TWO, JUMP),
                       np.where(canonical[k+3] != 0, ONE, FAIL)))
    return pairs, canonical, extra, tag


def synthetic():
    # Build reachable rows by legal jumps. The last jump into K is also h=2.
    # Choose the third reciprocal coefficient equal to A0: f' will be zero.
    rng = np.random.default_rng(1900911)
    n = 4095
    def word(low=0):
        return rng.integers(low, 4096, n, dtype=np.int32)
    a = j.homogeneous(n)
    b = a[:0]
    v = np.arange(1, n+1, dtype=np.int32)
    nil = v ^ v
    for _ in range(K-2):
        a, b, _ = ag.forward(a, b, np.stack((word(1), word())), 1)
    a, b, _ = ag.forward(a, b, np.stack((nil, j.I[v], word(), word())), 2)
    j.eq(a[0], v)
    assert not b[0].any()

    def force(A, B, f):
        w = word()
        t = j.mul(w, j.sq(j.I[f]))
        z = j.mul(j.sq(f), A[0] ^ j.mul(f, j.sq(t)))
        e = np.stack((nil, f, w, z))
        d, q, _ = ag.forward(A, B, e, 2)
        assert not code(d, q)[:2].any()
        return e, d, q

    e, d, q = force(a, b, v[::-1])
    fresh, _, _ = force(d, q, v)
    x, y, residual = ag.backward(d, q, fresh, 2)
    j.eq(a, x)
    j.eq(b, y)
    j.eq(e, residual[:4])
    yield a, b, residual
    # Deliberately force the two kinds of partial exit from a rotated input.
    e = rng.integers(0, 4096, (8, n), dtype=np.int32)
    e[0] = v
    e[2] ^= j.mul(j.delta(a, b, e)[1], j.I[j.mul(j.sq(a[0]), v)])
    assert not j.delta(a, b, e)[1].any()
    e[:2, ::2] = 0
    yield a, b, e
    # Also force both stops immediately after a jump on the shared wires.
    r = rng.integers(0, 4096, (8, n), dtype=np.int32)
    r[0] = 0
    r[1] = v
    d, q, _ = ag.forward(a, b, r[:4], 2)
    nxt = r[4:]
    nxt[0] = v
    nxt[2] ^= j.mul(j.delta(d, q, nxt)[1], j.I[j.mul(j.sq(d[0]), v)])
    nxt[:2, ::2] = 0
    x, y, residual = ag.backward(d, q, nxt, 2)
    j.eq(a, x)
    j.eq(b, y)
    yield a, b, residual


def fixtures():
    src = j.data6()
    rows = len(src) + 3*4095
    buffers = [np.zeros((rows, 71), np.uint16) for _ in range(4)]
    before, mid, canonical, last = buffers
    levels = np.full((rows, 2), -1, np.int8)
    rotated = np.zeros(rows, bool)
    ids = np.empty(rows, np.int32)
    count = 0

    def append(a, b, e, raw, row_id):
        nonlocal count
        n = len(a[0])
        sl = slice(count, count+n)
        count += n
        ids[sl] = row_id
        rotated[sl] = b[0] == 0
        block = before[sl]
        block[:, ports(K)] = np.vstack((a, b)).T
        block[:, 2*K+1:2*K+5] = e[:4].T
        block[:, 2*K+5:] = raw[2*K+4:].T
        pair, straight, nxt, tag = word_pair(K, a, b, e)
        levels[sl, 0] = tag
        ok = tag >= JUMP
        # The next projection is an input fixture, preloaded on disjoint wires.
        # Neither the simulator nor its inverse can read the original syndrome.
        block[ok, 2*K+5:2*K+9] = nxt[:, ok].T
        mid[sl] = block
        mid[sl, ports(K+2)] = pair.T
        canonical[sl] = block
        canonical[sl, ports(K+2)] = straight.T
        if ok.any():
            d, qhat = pair[:K+3, ok], pair[K+3:, ok]
            q = straight[K+3:, ok]
            j.eq(q, code(d, qhat))
            _, out, _, nxt_tag = word_pair(K+2, d, q, nxt[:, ok])
            sub = np.flatnonzero(ok) + sl.start
            last[sub] = mid[sub]
            last[np.ix_(sub, ports(K+4))] = out.T
            levels[sub, 1] = nxt_tag

    for pos, x in j.pieces(src, 2048):
        z = np.vstack((j.homogeneous(x.shape[1]), x[:2*K+8]))
        deg = np.zeros(x.shape[1], np.int32)
        j.move(z, deg, 0, K, False, collections.Counter())
        ix = np.flatnonzero(deg == K)
        if len(ix):
            append(*ag.decode(z[:, ix], K), x[:70, ix], pos + ix)
    for n, (a, b, e) in enumerate(synthetic()):
        append(a, b, e, j.blank(70, len(a[0])), -1-n)
    assert np.all(levels[:count][ids[:count] == -1] == JUMP)
    assert set(levels[:count][ids[:count] == -2, 0]) == {ONE, FAIL}
    assert set(levels[:count][ids[:count] == -3, 1]) == {ONE, FAIL}
    return [x[:count] for x in buffers], levels[:count], ids[:count], rotated[:count]


def count_cases(lev, ids, rot):
    report = {}
    for cohort, lo, hi in (('weighted', 0, 102400), ('historical', 102400, 102414),
                           ('directed', 102414, 103078), ('synthetic', -3, 0)):
        ix = (lo <= ids) & (ids < hi)
        m1, m2 = lev[ix].T
        tab = lambda labels: {k: j.pop(labels == i) for i, k in enumerate(TAGS)}
        report[cohort] = dict(input_rows=int(hi-lo) if lo >= 0 else 12285,
                              reached_23=len(m1), reached_25=j.pop(m2 >= 0),
                              input_B0_zero=j.pop(rot[ix]), at_23=tab(m1), at_25=tab(m2),
                              following_jump=tab(m2[m1 == JUMP]))
    return report


def physical(rows, mask_rows, depth, persist):
    # All gates, including the inverse, read only physical pins.
    # A branch ending at degree K or K+1 is tested with the same first window.
    payload = rows[0][mask_rows]
    n = len(payload)
    rec = dict(rows=n, input_sha256=j.sha(payload))
    for back in (False, True):
        s = g.ExactGateSim(pack(payload.T) + [0], n, 36, 853)
        # Start a new simulator from actual output for the inverse.
        phase = ag.phase_probe(s, 852) if back else 0
        first_ops = s.ops.copy()
        windows = {}
        for h in (reversed(range(depth)) if back else range(depth)):
            k = K + 2*h
            start = s.t_count()
            mid = s.next_mid
            count = gates(s, k, back, persist)
            delta = s.t_count() - start
            assert delta == sum(count.values())
            assert s.phase == phase and s.peak == 889
            payload = unpack(s, WORDS, n)
            cut = h + (0 if back else 1)
            target = rows[(0, 1 if persist else 2, 3)[cut]][mask_rows]
            j.eq(payload, target)
            del target
            windows[str(k)] = dict(T=delta, HMR=s.next_mid-mid, parts_T=count,
                                   output_sha256=j.sha(payload))

        rec['inverse' if back else 'forward'] = dict(
            windows=windows, T=s.t_count(), peak_Q=s.peak, HMR=s.next_mid,
            sign_lane_pairs=s.hmr_checked_lanes, ops=dict(s.ops-first_ops),
            phase_probe_lanes=phase.bit_count())
        del s
    assert j.sha(payload) == rec['input_sha256']
    rec.update(failed_values=0, failed_phases=0, unclean_scratch=0)
    return rec


def save(name, value):
    (HERE / name).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                     indent=2) + '\n', encoding='utf-8')


def main():
    rows, lev, ids, rot = fixtures()
    counts = count_cases(lev, ids, rot)
    print('CASES', counts, flush=True)
    assert counts['weighted']['reached_25'] >= 100000
    full = lev[:, 0] >= JUMP
    tests = {}
    for persist, name in [(True, 'carried'), (False, 'exchange')]:
        short = physical(rows, ~full, 1, persist)
        long = physical(rows, full, 2, persist)
        for tag in ('forward', 'inverse'):
            measured = long[tag]['windows']
            assert short[tag]['windows'][str(K)]['parts_T'] == measured[str(K)]['parts_T']
            print(name, tag, long[tag]['T'], measured, flush=True)
        tests[name] = dict(through_25=long, stopped_before_25=short)
    a, b = [v['through_25'] for v in tests.values()]
    assert a['input_sha256'] == b['input_sha256']
    assert a['forward']['windows']['25']['output_sha256'] == b['forward']['windows']['25']['output_sha256']
    for tag in ('forward', 'inverse'):
        assert a[tag]['T'] == 84*K+2002 + 96*(K+2)+2150
        assert b[tag]['T'] == 96*K+2002 + 96*(K+2)+2002
        assert b[tag]['T']-a[tag]['T'] == 12*K-148
    scope = ('Două ferestre E la grad atins 23. La intrare A,B canonice, '
             'E[:4] și proiecția următoare preîncărcată pe fire disjuncte. '
             'Pe traseele ajunse la 25 ieșirea fizică de la 27 este identică '
             'în ambele variante, inclusiv pentru opriri la 25 sau 26.')
    missing = ['Intrări sub gradul public, trecerea la următorul bloc după o oprire și salturi mai lungi.',
               'Proiecția E, conversia B/R și rutarea spre prefix și ieșire.',
               'Integrarea în decodor, costul și lățimea globale.']
    charges = dict(carried_T_per_direction=a['forward']['T'],
                   exchange_T_per_direction=b['forward']['T'],
                   saved_T_per_direction=12*K-148, saved_T_round_trip=2*(12*K-148),
                   exchange_avoided_T_per_direction=12*(K+1),
                   extra_header_T_per_direction=12, extra_lift_T_per_direction=148,
                   peak_Q=889, weighted_matched=counts['weighted']['reached_25'],
                   matched_rows=a['rows'], stopped_before_25=j.pop(~full),
                   phase_errors=0, value_errors=0, unclean_scratch=0)
    for name in tests:
        all_passes = [block[t] for block in tests[name].values() for t in ('forward', 'inverse')]
        charges[name+'_sign_lane_pairs'] = sum(m['sign_lane_pairs'] for m in all_passes)
    verified = dict(scope=scope, script_sha256=j.digest(HERE/'check.py'),
                    tape_sha256=j.sha(j.data6()), charges=charges, cohorts=counts, circuits=tests,
                    comparison='Două circuite locale noi. Economie măsurată doar pe lanțul cu aceleași porturi externe.',
                    units='T este un CCX sau CCZ. HMR numără rezultate măsurate, semnele se verifică separat pe fiecare intrare.')
    projected = dict(build=False, net_saving=None, full_T=None, full_Q=None,
                     score=None, missing=missing, carried_internal_T_per_direction='84*m+2150',
                     local_saved_T_per_join_per_direction='12*m-148',
                     condition='Aceeași familie de porți la alte grade, fără cost de schimbare a proiecției.')
    handoff = dict(track='max_lift', source_call='python -I -B ..\\guard.py check.py',
                   scope=scope, verified=charges, projected=projected, missing=missing,
                   build=False, net_saving=None)
    save('receipt.json', dict(VERIFIED=verified, PROJECTED=projected))
    save('handoff.json', handoff)
    print('VERIFIED', charges, flush=True)


if __name__ == '__main__':
    main()

