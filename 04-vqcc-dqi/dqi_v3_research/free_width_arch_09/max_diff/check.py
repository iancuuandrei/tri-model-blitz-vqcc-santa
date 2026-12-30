# SPDX-License-Identifier: Apache-2.0
r"""Public fixed DQI experiment. Run in max_diff via python -I -B ..\guard.py check.py.
Two exact local gate tests. The middle self-delimiting Euclidean transform
is a word program. Its NumPy arrays batch lanes, not physical qubits.
"""
from pathlib import Path
from collections import Counter
import json
import sys

HERE = Path(__file__).resolve().parent
ROUND = HERE.parent
sys.path.insert(0, str(ROUND/'chair'))
import double35 as ref
import defer13 as gg
from chart import cross, hold, axpy, powrow

np, mul, inv, eq = ref.np, ref.mul, ref.I, ref.eq
N = 17


def paired_rows(raw):
    """Reverse complete c=2 blocks only. These rows set up the tests."""
    tape, m = ref.paired(raw, Counter())
    rev = np.zeros_like(tape)
    idx = np.zeros(len(m), np.int32)
    for i in range(0, 70, 2):
        hit = np.flatnonzero(idx == i)
        if not len(hit):
            continue
        for ell, subset in ref.groups(ref.first(tape[i:, hit])):
            col = hit[subset]
            if ell == 70-i:
                continue
            j = i + 2*(ell+1)
            assert j <= 70
            rev[70-j:70-i, col] = tape[i:j, col]
            idx[col] = j
    eq(idx, 2*m)
    for k, col in ref.groups(m):
        rev[:2*k, col] = rev[70-2*k:, col].copy()
        rev[2*k:, col] = 0
    a, b, deg, _, _ = ref.normal(rev)
    eq(deg, m)
    out = ref.blank(71, len(m))
    for k, col in ref.groups(m):
        w, p = a[:k+1, col], b[:k, col]
        assert w[0].all() and w[-1].all()
        trunc = ref.prod(w, raw[:, col])[:70]
        eq(trunc[:k], p)
        assert not trunc[k:].any()
        out[:k+1, col] = w[::-1]
        out[36:36+k, col] = p[::-1]
    return out


def dot(x, y):
    return np.bitwise_xor.reduce(mul(x, y), axis=-2)


def divide_row(z, b, up=False, inverse=False):
    """One division, or its inverse or transpose, in the same coefficient slots.
    Down, forward: R^-1. Up, forward: R^-T. Down, return: R^T. Up, return: R.
    R has lower columns 1,...,T^(e-1), then b,...,T^(h-1)b.
    """
    e = len(b)-1
    assert b[e].all()
    scale = b[e] if inverse else inv[b[e]]
    direction = range(z.shape[-2]-e)
    for i in (direction if up else reversed(direction)):
        lo, top = z[..., i:i+e, :], z[..., i+e, :]
        if not up:
            top[:] = mul(top, scale)
        if e:
            if up ^ inverse:
                top ^= dot(b[:e], lo)
            else:
                lo ^= mul(b[:e], top[..., None, :])
        if up:
            top[:] = mul(top, scale)


def block(z, q, solve):
    """J(q)_(i,j)=q_(1+i+j). One anti-triangle per RHS, in place."""
    h = len(q)-1
    assert q[-1].all() and z.shape[1] == h
    if not solve:
        z[:] = z[:, ::-1].copy()
    a = inv[q[-1]] if solve else q[-1]
    for i in (reversed(range(h)) if solve else range(h)):
        if not solve:
            z[:, i] = mul(z[:, i], a)
        if i+1 < h:
            z[:, i] ^= dot(q[h-1:i:-1], z[:, i+1:])
        if solve:
            z[:, i] = mul(z[:, i], a)
    if solve:
        z[:] = z[:, ::-1].copy()


def descend(L, Z, inverse, counts=None):
    """35 locator words + 34 data words. No degree or pivot list is supplied.
    L[:2d+1] contains u[0:d+1], v[0:d]. The tape occupies its complement.
    """
    cursor = np.full(L.shape[1], N, np.int32)
    ordinary = np.ones(L.shape[1], bool)
    for d in range(N, 0, -1):
        ids = np.flatnonzero(cursor == d)
        if not len(ids):
            continue
        for e, sel in ref.groups(ref.degree(L[d+1:2*d+1, ids])):
            if e < 0:
                continue
            ix = ids[sel]
            h = d-e
            if counts is not None:
                counts[h] += len(ix)
            if h != 1:
                ordinary[ix] = False
            u, v = L[:d+1, ix], L[d+1:2*d+1, ix]
            assert u[-1].all() and not v[e+1:].any()
            b = v[:e+1]
            divide_row(u, b)
            q = u[e:]
            p = Z[:, :d, ix]
            divide_row(p, b, inverse=inverse)
            block(p[:, e:], q, not inverse)
            # Pure permutation after division. The zero pad is the high part of v.
            L[:2*d+1, ix] = np.vstack((b, u[:e], v[e+1:], q[::-1]))
            Z[:, :d, ix] = p
            cursor[ix] = e
    for s, ix in ref.groups(cursor):
        assert not L[:s, ix].any() and L[s, ix].all()
        assert not L[s+1:2*s+1, ix].any()
        assert not Z[:, :s, ix].any()
    eq(ref.first(L), cursor)
    return ordinary & (cursor == 0)


def ascend(L, Z, inverse):
    # Re-read the stopping order and every block size ONLY from L.
    cursor = ref.first(L)
    for e in range(N):
        ids = np.flatnonzero(cursor == e)
        if not len(ids):
            continue
        for gap, sel in ref.groups(ref.first(L[2*e+1:, ids])):
            ix = ids[sel]
            h = gap+1
            d = e+h
            assert d <= N
            b, low = L[:e+1, ix], L[e+1:2*e+1, ix]
            pad = L[2*e+1:2*e+h, ix]
            assert not pad.any()
            q = L[2*e+h:2*d+1, ix][::-1]
            assert q[-1].all()
            u = np.vstack((low, q))
            divide_row(u, b, up=True, inverse=True)
            z = Z[:, :d, ix]
            divide_row(z, b, up=True, inverse=inverse)
            L[:2*d+1, ix] = np.vstack((u, b, pad))
            Z[:, :d, ix] = z
            cursor[ix] = d
    assert (cursor == N).all()


def middle(rows, inverse=False, counts=None):
    a, c, x, y = view(rows)
    L = np.vstack((a, c[:-1]))
    Z = np.stack((x[:-1], y))
    regular = descend(L, Z, inverse, counts)
    s = ref.first(L)
    ascend(L, Z, inverse)
    eq(L, np.vstack((a, c[:-1])))
    x[:-1], y[:] = Z[0], Z[1]
    return s, regular


def view(rows):
    # c[-1] and x[-1] are the two singleton slots. Works for a list of wires too.
    return rows[:36:2][::-1], rows[1:36:2][::-1], rows[36::2][::-1], rows[37::2][::-1]


def enter(rows, backward=False):
    a, c, x, _ = view(rows)
    for r in (c, x):
        if not backward:
            r[-1] = mul(r[-1], inv[a[-1]])
        r[:-1] ^= mul(a[:-1], r[-1])
        if backward:
            r[-1] = mul(r[-1], a[-1])


def finish(rows, backward=False):
    a, c, x, y = view(rows)
    rev = rows[36:][::-1]
    if not backward:
        c[:-1] ^= mul(a[:-1], c[-1])
        c[-1] = mul(c[-1], a[-1])
        x[-1] ^= dot(c[1:], x[:-1])
        # h_even = H^-1 y, h_odd = H^-1 x. Swap by public wire interpretation.
        rev[:-1] = rev[:-1].reshape(17, 2, -1)[:, ::-1].reshape(34, -1).copy()
    for i in (range(34) if backward else reversed(range(34))):
        if not backward:
            rev[i] = mul(rows[0], rev[i])
        if i:
            rev[i] ^= dot(rows[1:i+1], rev[i-1::-1])
        if backward:
            rev[i] = mul(inv[rows[0]], rev[i])
    if backward:
        rev[:-1] = rev[:-1].reshape(17, 2, -1)[:, ::-1].reshape(34, -1).copy()
        x[-1] ^= dot(c[1:], x[:-1])
        c[-1] = mul(c[-1], inv[a[-1]])
        c[:-1] ^= mul(a[:-1], c[-1])


def first_boundary(entered, solved):
    """Word checkpoints at the two ends of the uncompiled middle.
    Active: store q0,q1 and both high quotients before J^-1.
    Bypass: the missing routine must do the entire residual solve.
    """
    early, late = entered.copy(), solved.copy()
    a, c, x, y = view(early)
    v = c[:-1]
    on = v[-1] != 0
    if on.any():
        b = v[:, on]
        for r in (a, x[:-1], y):
            p = r[:, on]
            divide_row(p, b)
            r[:, on] = p
        u, _, l, r = view(late)
        u[:, on] = a[:, on]
        l[-2, on], r[-1, on] = x[-2, on], y[-1, on]
        # Independent check of the transposed high coordinates and J(q1) solve.
        for r, want in zip((l[:-1], r), (view(solved)[2][:-1], view(solved)[3])):
            z = r[:, on]
            z[-1] = mul(z[-1], inv[a[-1, on]])
            divide_row(z, b, up=True)
            eq(z, want[:, on])
    return early, late, int(on.sum())


def canonical(src, final, m):
    """Independent coefficient check: reduce Z, remove X^33, test D' K = P."""
    out = np.zeros_like(src)
    eq(src[:36], final[:36])
    for k, cols in ref.groups(m):
        d, p = src[:k+1, cols], src[36:36+k, cols]
        z = final[36:, cols][::-1]
        out[:k+1, cols] = mul(d, inv[d[0]])
        if k == 0:
            assert not z.any()
            continue
        t = ref.rem(z, d)
        for _ in range(33):
            c = mul(t[0], inv[d[0]])
            t = np.vstack((t[1:], np.zeros_like(t[:1]))) ^ mul(d[1:], c)
        out[36:36+k, cols] = t
        der = np.zeros_like(t)
        der[::2] = d[1::2]
        eq(ref.rem(ref.prod(der, t), d), p)
    return out


def evaluate(coef, grid):
    y = np.zeros_like(grid)
    for c in coef[::-1]:
        y = mul(y, grid) ^ c
    return y


def scan(raw, out):
    """Scalar public-point reference. Only a sample of the certified rows is scanned."""
    r = np.arange(1, 4096, dtype=np.int32)
    support = r[evaluate(out[:36], r) == 0]
    assert len(support) == int(np.flatnonzero(out[:36])[-1])
    weight = evaluate(out[36:][::-1], support)
    for _ in range(33):
        weight = mul(weight, inv[support])
    assert weight.all()
    for s in raw:
        assert np.bitwise_xor.reduce(weight) == s
        weight = mul(support, weight)


def transform(src, counts=None):
    st = src.copy()
    enter(st)
    split = st.copy()
    stop, regular = middle(st, counts=counts)
    early, late, active = first_boundary(split, st)
    finish(st)
    dest = st.copy()
    finish(st, True)
    ret, _ = middle(st, True)
    eq(ret, stop)
    eq(st, split)
    enter(st, True)
    eq(st, src)
    return dest, early, late, active, stop, regular


# Physical gate fragments. No state substitution inside either test.
def gate_enter(s, w, back):
    a, c, x, _ = view(w)
    r = a[-1]
    packet = gg.make(s, r, False)
    for row in (c, x):
        if not back:
            gg.scale(s, r, packet, row[-1], True)
        for t, dst in zip(a[:-1], row[:-1]):
            gg.xorprod(s, t, row[-1], dst)
        if back:
            gg.scale(s, r, packet, row[-1], False)
    gg.clear(s, r, packet, False)


def tri(s, d, p, z, back):
    """In-place non-unit lower triangular Toeplitz multiplication (or division)."""
    if len(z) == 1:
        gg.scale(s, d[0], p, z[0], back)
        return
    k = len(z)//2
    hi, lo = z[k:], z[:k]
    tri(s, d, p, lo if back else hi, back)
    cross(s, d[1:len(z)], lo, hi)
    tri(s, d, p, hi if back else lo, back)


def gate_finish(s, w, back):
    a, c, x, y = view(w)
    out = [t for pair in zip(y, x[:-1]) for t in pair]
    packet = gg.make(s, a[-1], False)

    def locator():
        if back:
            gg.scale(s, a[-1], packet, c[-1], True)
        for t, dst in zip(a[:-1], c[:-1]):
            gg.xorprod(s, t, c[-1], dst)
        if not back:
            gg.scale(s, a[-1], packet, c[-1], False)

    def high():
        for u, v in zip(c[1:], x[:-1]):
            gg.xorprod(s, u, v, x[-1])

    if back:
        tri(s, w[:36], packet, out, True)
        high()
        locator()
    else:
        locator()
        high()
        tri(s, w[:36], packet, out, False)
    gg.clear(s, a[-1], packet, False)
    return w[:36] + (out + [x[-1]])[::-1]


def masked_add(s, flag, scalar, coeff, dst):
    q, close = gg.mask(s, flag, scalar)
    for t, a in zip(coeff, dst):
        gg.xorprod(s, q, t, a)
    close()


def masked_dot(s, flag, v, z, high):
    q = s.alloc(12)
    for x, y in zip(v, z):
        gg.xorprod(s, x, y, q)
    for i, j in zip(q, high):
        s.ccx(flag, i, j)
    debt = s.hmr(q)
    for x, y in zip(v, z):
        gg.payprod(s, x, y, debt)
    s.settle(debt)


def update_u(s, flag, a, v):
    """a_low += (q0+q1*T)*v_low mod T^e. e+1 products shared across e slots."""
    x, done_x = gg.mask(s, flag, a[-2])
    y, done_y = gg.mask(s, flag, a[-1])
    e = len(v)-1
    assert e == len(a)-2 and e > 0
    for k, row in enumerate(gg.table(e+1)):
        z, drop = hold(s, v[:-1], powrow(k, e))
        axpy(s, y, x, k)
        gg.ag.spread(s, x, z, a[:-2], row[:e])
        axpy(s, y, x, k)
        drop()
    done_y()
    done_x()


def gate_step(s, w, entry, back):
    """One exact paired step d=17 -> 16, or identity for a zero pivot.
    Entry stores both high quotients. Exit pays J^-1 and the transposed update.
    """
    a, c, x, y = view(w)
    v, rows = c[:-1], (x[:-1], y)
    b = v[-1]
    flag = s.alloc(1)
    gg.zero(s, b, flag)
    s.cx(flag, b[0])
    s.x(flag)  # enable=1 on nonzero. b is now always a unit.

    def heads(undo, bi):
        if not undo:
            gg.scale(s, b, bi, a[-1], True)
        else:
            gg.scale(s, b, bi, a[-2], False)
        masked_add(s, flag, a[-1], [v[-2]], [a[-2]])
        if not undo:
            gg.scale(s, b, bi, a[-2], True)
        else:
            gg.scale(s, b, bi, a[-1], False)

    def central(divide):
        qi = gg.make(s, a[-1], False)
        for r in rows:
            gg.filtered(s, flag, a[-1], qi, r[-1], divide)
        gg.clear(s, a[-1], qi, False)

    if not entry and not back:
        central(True)
    bi = gg.make(s, b, False)
    down = entry ^ back
    if down:
        heads(False, bi)
    else:
        update_u(s, flag, a, v)
    for z in rows:
        if entry:
            if not back:
                gg.scale(s, b, bi, z[-1], True)
            masked_add(s, flag, z[-1], v[:-1], z[:-1])
            if back:
                gg.scale(s, b, bi, z[-1], False)
        else:
            if back:
                gg.scale(s, b, bi, z[-1], False)
            masked_dot(s, flag, v[:-1], z[:-1], z[-1])
            if not back:
                gg.scale(s, b, bi, z[-1], True)
    if down:
        update_u(s, flag, a, v)
    else:
        heads(True, bi)
    gg.clear(s, b, bi, False)
    if not entry and back:
        central(False)
    s.x(flag)
    s.cx(flag, b[0])
    gg.zero(s, b, flag)
    s.release(flag)


def test_piece(src, dest, entry):
    n = len(src)
    w = [list(range(12*i, 12*i+12)) for i in range(71)]
    s = gg.g.ExactGateSim(gg.pack(src.T), n, 37, 852)
    before = s.v.copy()
    ledger = {}

    def run(name, op, *args):
        t = s.t_count()
        val = op(s, w, *args)
        assert s.live == 852 and not s.hmr_targets and all(s.v[j] == 0 for j in s.spare)
        ledger[name] = s.t_count()-t
        return val

    if entry:
        run('split', gate_enter, False)
        run('descend', gate_step, True, False)
        gg.equal(s, w, dest.T)
    else:
        run('ascend', gate_step, False, False)
        order = run('finish', gate_finish, False)
        gg.equal(s, order, dest.T)
    t = s.t_count()
    mid, ops = s.next_mid, s.ops.copy()
    phase = gg.ag.phase_probe(s, 852)
    after = s.ops.copy()
    if entry:
        run('undo_descend', gate_step, True, True)
        run('undo_split', gate_enter, True)
    else:
        run('undo_finish', gate_finish, True)
        run('undo_ascend', gate_step, False, True)
    record = gg.ag.measurement(s, before, phase, ops, mid, n, t, s.t_count()-t, after)
    assert record['peak_Q'] <= 889
    assert record['failed_values'] == record['failed_phases'] == record['unclean_scratch'] == 0
    record.update(parts_T=ledger, lanes=n, input_sha256=ref.sha(src), output_sha256=ref.sha(dest))
    print('VERIFIED gate', n, ledger, record['peak_Q'], flush=True)
    return record


def synthetic():
    # 35 basis vectors for each possible first Euclidean gap, with no splitting
    # promise on these extra square-free locators. Then one split locator at all scales.
    basis = ref.blank(71, 35*N)
    for h in range(1, N+1):
        col = slice(35*(h-1), 35*h)
        a, c, _, _ = view(basis[:, col])
        a[0] = a[-1] = 1
        c[:] = mul(a, 2)
        c[N-h] ^= 1
        basis[36:, col] = np.eye(35, dtype=np.int32)
    assert basis[35].all()
    fixture = ref.blank(71, 1)
    fixture[0] = fixture[36] = 1
    for i in range(1, 36):
        old = fixture[:i].copy()
        fixture[:i] = mul(old, i)
        fixture[1:i+1] ^= old
    assert not evaluate(fixture[:36, 0], np.arange(1, 36, dtype=np.int32)).any()
    variants = mul(fixture, np.arange(1, 4096, dtype=np.int32))
    return np.hstack((basis, variants))


def histogram(x):
    return {str(k): int(n) for k, n in sorted(x.items())}


def run():
    print('BEGIN singular parity transform on reversed rows', flush=True)
    data = ref.data6()
    digest = ref.sha(data)
    assert digest == '4287662131e3d3ee235fc92cbe21abce321950db447ee554f4bd4d903ec979f8'
    known = ref.read(ROUND/'receipts'/'lookahead.json')['VERIFIED']['cohorts']
    extra = synthetic()
    n = len(data)+extra.shape[1]
    ports = np.empty((4, n, 71), np.uint16)
    verified = dict(tape_sha256=digest, cohorts={})
    offset = 0

    def record(*rows):
        nonlocal offset
        length = rows[0].shape[1]
        for j, r in enumerate(rows):
            ports[j, offset:offset+length] = r.T
        offset += length

    out, first, last, active, stop, regular = transform(extra)
    eq(stop, np.zeros(extra.shape[1], np.int32))
    canonical(extra, out, ref.degree(extra[:36]))
    assert (out[36:, -4095:] == out[36:, -1:]).all()
    verified['synthetic'] = dict(first_gap_basis_rows=N*35, field_scales=4095, scale_fixture_roots=[1, 35],
        nonzero_first_pivot=active, scale_changing_scan_rows=0, failed=0)
    record(extra, first, last, out)
    del extra, first, last, out
    witness = None
    for name in ('weighted', 'historical', 'directed'):
        stats = Counter()
        stop_hist = Counter()
        degrees = set()
        source = data[ref.COHORTS[name]]
        counts = Counter()
        hashes = ref.Hs('normalized_terminal', 'scaled_DP', 'scan_DZ')
        for pos, part in ref.pieces(source, 4096):
            raw = part[:70]
            src = paired_rows(raw)
            m = ref.degree(src[:36])
            out, one, two, active, stop, regular = transform(src, stats)
            eq(stop, (35-m)//2)
            stop_hist.update(map(int, stop))
            record(src, one, two, out)
            can = canonical(src, out, m)
            for h, row in zip(hashes.values(), (can, src, out)):
                h.update(ref.canonical_bytes(row))
            for k in set(map(int, m))-degrees:
                col = int(np.flatnonzero(m == k)[0])
                scan(raw[:, col], out[:, col])
                degrees.add(k)
            normal35 = np.flatnonzero(regular & (m == 35))
            if witness is None and len(normal35):
                j = int(normal35[0])
                witness = dict(cohort=name, zero_based_index=pos+j,
                               D=src[:36, j].tolist(), P=src[36:, j].tolist())
            counts.update(rows=len(m), full_regular_35=len(normal35), first_pivot=active,
                          zero_pivot=len(m)-active, zero_support=int((m == 0).sum()),
                          D0_not_one=int((src[0] != 1).sum()),
                          nonmonic=int((src[m, np.arange(len(m))] != 1).sum()))
        h = ref.hexes(hashes)
        assert h['normalized_terminal'] == known[name]['hashes']['normalized_terminal']
        assert counts['rows'] == len(source)
        verified['cohorts'][name] = dict(counts, euclidean_gaps=histogram(stats),
            gcd_degrees=histogram(stop_hist), scan_degrees=sorted(degrees),
            full_grid_scans=len(degrees), hashes=h, failed=0)
        print('VERIFIED words', name, dict(counts), h['normalized_terminal'], flush=True)
    assert offset == n and witness is not None
    verified.update(regular_witness=witness, word_rows=n, failed_word_roundtrips=0,
                    scan_relation='Z(r) = r^33 P(r)/Dprime(r) whenever D(r)=0 and r!=0')
    del src, one, two, out, can, part, raw
    entry = test_piece(ports[0], ports[1], True)
    finish_test = test_piece(ports[2], ports[3], False)
    subtotal = sum(r['forward_T']+r['return_T'] for r in (entry, finish_test))
    verified['gates'] = dict(entry=entry, exit=finish_test, isolated_round_trip_subtotal_T=subtotal,
        simultaneous_data_bits=852, tested_together=False,
        scope='Separate circuits. For v16=0 the local Euclidean step is bypassed. The middle solve is external.')
    # Restricted tariff, no pricing of arbitrary nonlinear gate designs.
    payload = 4*sum(range(17))
    fused = 6*sum(range(17))
    assert 2*42*payload == 45696 and 2*42*fused == 68544
    missing = ['coherent middle solve and routing including skips',
               'whole-path width, gate, HMR and phase checks', 'upstream and Chien integration']
    projected = dict(build=False, net_saving=None, full_T=None, full_Q=None,
        new_score=None, missing=missing, target_round_trip_T_exclusive=45000,
        factorized_model=dict(product_T=42, payload_products_one_way_at_least=payload,
            payload_round_trip_T_at_least=2*42*payload,
            coupled_products_one_way_at_least=fused,
            coupled_round_trip_T_at_least=2*42*fused,
            assumptions='All 17 unit pivots, separate generic bilinear layers, one side v and one side other operands. Same tariff on inverse. Includes no other fees.'))
    handoff = dict(track='max_diff', source_call=r'python -I -B ..\guard.py check.py',
        scope='Reversed paired D,P -> D,Z. Singular parity Bezoutian, in-row tape and transpose. Two isolated gate fragments.',
        verified=dict(word_rows=n, benchmark_rows=len(data), canonical_hashes_match=True,
            peak_Q_local=max(entry['peak_Q'], finish_test['peak_Q']),
            local_subtotal_round_trip_T=subtotal, failed=0),
        projected=projected['factorized_model'], missing=missing, build=False, net_saving=None)
    for path, obj in [('receipt.json', dict(VERIFIED=verified, PROJECTED=projected)),
                      ('handoff.json', handoff)]:
        (HERE/path).write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n',
                               encoding='utf-8')
    print('VERIFIED local subtotal round trip T', subtotal, 'full circuit not priced', flush=True)


if __name__ == '__main__':
    run()

