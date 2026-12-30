# SPDX-License-Identifier: Apache-2.0
r"""Four adjacent pivots on the paired DQI interface, GF(4096).
Run in max_fuse with the CPU prefix and python -I -B ..\guard.py check.py.
Fixed wire program. The exact gate simulator and frame primitives are from
the Apache-2.0 DQI experiments imported through dual35 and dual_frame35.
"""
from pathlib import Path
from collections import Counter
import hashlib
import json
import sys

lab = Path(__file__).resolve().parents[2]
r9 = lab / 'free_width_arch_09'
sys.path.insert(0, str(r9 / 'chair'))
import dual35 as j
import dual_frame35 as frames

np, mul, inv = j.np, j.mul, j.I
N = 17
# Each L denotes four consecutive pivots, with a single delayed low update.
FUSE = (4, 4, 4, 1, 1, 1, 1, 1)


def add_product(s, q, src, dst):
    """dst += [X^0 .. X^(m-1)] (q0+q1 X) src, in m+1 products."""
    m = len(dst)
    assert m == len(src)
    if m <= 1:
        if m:
            j.xorprod(s, q[0], src[0], dst[0])
        return
    for t, weights in enumerate(j.table(m+1)):
        x, done = j.hold(s, src, j.powrow(t, m))
        j.axpy(s, q[1], q[0], t)
        j.ag.spread(s, x, q[0], dst, weights[:m])
        j.axpy(s, q[1], q[0], t)
        done()


def erase_dot(s, target, x, y):
    """Pay each sign directly from the unmodified factors."""
    debt = s.hmr(target)
    for a, b in zip(x, y, strict=True):
        j.payprod(s, a, b, debt)
    s.settle(debt)


def wing(s, a, b, q, src, low, transpose):
    """low += src (q a + sum(b)), or the transpose w.r.t. low, a, b."""
    m = len(low)
    u, v = s.alloc(12), s.alloc(12)
    if transpose:
        for t, weights in enumerate(j.table(m+1)):
            x, done_x = j.hold(s, src, j.powrow(t, m))
            y, done_y = j.hold(s, low, weights[:m])
            j.ag.spread(s, x, y, [u, v], [1, t])
            done_y()
            done_x()
        for dst in b:
            j.add(s, u, dst)
        for z, k in zip((u, v), q, strict=True):
            j.xorprod(s, z, k, a)
        erase_dot(s, v, src[:-1], low[1:])
        erase_dot(s, u, src, low)
    else:
        for z, k in zip((u, v), q, strict=True):
            j.xorprod(s, a, k, z)
        for x in b:
            j.add(s, x, u)
        add_product(s, [u, v], src, low)
        for x in b:
            j.add(s, x, u)
        erase_dot(s, v, [a], [q[1]])
        erase_dot(s, u, [a], [q[0]])


def transfer(s, rows, E, F, q2, q3, transpose):
    m = len(E)
    start = s.t_count()
    for z in rows:
        a, b, c, d = z[m:m+4][::-1]
        wing(s, a, [b, d], q2, E, z[:m], transpose)
        wing(s, d, [a, c], q3, F, z[:m], transpose)
    assert s.t_count() - start == 2*(2*(m+1)+4)*42


def initial(s, a, b, restore):
    """Make C=A mod B, or restore A from the quotient in A[17]."""
    u = j.make(s, b[-1], False)
    if not restore:
        j.scale(s, b[-1], u, a[-1], True)
    for x, y in zip(b[:-1], a[:-1], strict=True):
        j.xorprod(s, a[-1], x, y)
    if restore:
        j.scale(s, b[-1], u, a[-1], False)
    j.clear(s, b[-1], u, False)


def move_lead(s, src, dst):
    # If dst=0, move the nonzero lead src onto it. Inverse exchanges roles.
    z = s.alloc(1)
    j.zero(s, dst, z)
    j.cswap(s, z, src, dst)
    j.zero(s, src, z)
    s.release(z)


def diagonal(s, q1, rows, back):
    # q1=0 on the artificial idle suffix. Make a unit, then erase the flag.
    z = s.alloc(1)
    j.zero(s, q1, z)
    s.cx(z, q1[0])
    u = j.make(s, q1, False)
    for dst in rows:
        j.scale(s, q1, u, dst, not back)
    j.clear(s, q1, u, False)
    s.cx(z, q1[0])
    j.zero(s, q1, z)
    s.release(z)


def pivot(s, a, c, rows, m, qpair, delayed, up, back, costs):
    """Only public wire names and the fixed schedule reach this function."""
    e = len(c)-1
    assert len(a) == e+2 and 0 <= m <= e
    q = a[-2:]
    transpose = up != back
    t = s.t_count()

    def charge(kind):
        nonlocal t
        costs[kind] += s.t_count()-t
        t = s.t_count()

    def tail():
        if delayed:
            # Just one coefficient spills into the high part. The other
            # m coefficients still hold R2 until pivot 4 has scaled its RHS.
            assert e == m+1 and m
            j.xorprod(s, q[0], c[m], a[m])
            j.xorprod(s, q[1], c[m-1], a[m])
        else:
            add_product(s, q, c[:e], a[:e])
        charge('den_low')

    if up:
        tail()
    else:
        move_lead(s, a[-1], c[e])
        charge('markers')
    u = j.make(s, c[e], False)
    charge('den_inverse')

    def last_digit():
        if up:
            j.scale(s, c[e], u, q[0], False)
        if e:
            j.xorprod(s, q[1], c[e-1], q[0])
        if not up:
            j.scale(s, c[e], u, q[0], True)
        charge('den_heads')

    def rh():
        for z in rows:
            if not up:
                j.scale(s, c[e], u, z[e], not back)
            for i in range(m, e):
                if transpose:
                    j.xorprod(s, c[i], z[i], z[e])
                else:
                    j.xorprod(s, c[i], z[e], z[i])
            if up:
                j.scale(s, c[e], u, z[e], not back)
        charge('rhs_direct')

    def fused():
        assert m == e
        q2, q3 = qpair
        E, F = c[:m], a[:m]
        if up:
            add_product(s, q3, F, E)
            charge('den_low')
        transfer(s, rows, E, F, q2, q3, transpose)
        charge('rhs_fused')
        if not up:
            add_product(s, q3, F, E)
            charge('den_low')

    if not up:
        j.scale(s, c[e], u, q[1], True)
        charge('den_heads')
        rh()
        if qpair:
            fused()
        last_digit()
    else:
        last_digit()
        if qpair:
            fused()
        rh()
        j.scale(s, c[e], u, q[1], False)
        charge('den_heads')
    j.clear(s, c[e], u, False)
    charge('den_inverse')
    if not up:
        tail()
    else:
        move_lead(s, c[e], a[-1])
        charge('markers')
    s.check_clean()


def wire_list(A, B, plan):
    # Compile-time aliases only. Each tape pair lives in two consumed words.
    assert sum(plan) == N
    steps = []
    a, c = B, A[:-1]
    for width in plan:
        assert width in (1, 4)
        m = 0 if width == 1 else len(c)-width
        qs = []
        for i in range(width):
            steps.append((a, c, m, qs[1:3] if i == 3 else None, width == 4 and i == 2))
            qs.append(a[-2:])
            a, c = c, a[:-2]
    assert len(a) == 1 and not c
    return steps


def core(s, w, back, plan):
    A, B = w[:36:2], w[1:36:2]
    rows = (w[36:70:2], w[37:70:2])
    steps = wire_list(A, B, plan)
    start = s.t_count()
    initial(s, A, B, False)
    before = s.t_count()
    sides = {}
    for up in (False, True):
        costs = Counter()
        tick = s.t_count()
        for a, c, m, qp, lag in (reversed(steps) if up else steps):
            pivot(s, a, c, rows, m, qp, lag, up, back, costs)
        assert s.t_count()-tick == sum(costs.values())
        sides['restore_and_ascend' if up else 'mutate_and_descend'] = dict(costs)
        if not up:
            tick = s.t_count()
            for a, c, *_ in steps:
                diagonal(s, a[-1], [z[len(c)-1] for z in rows], back)
            sides['diagonal'] = s.t_count()-tick
    undo = s.t_count()
    initial(s, A, B, True)
    sides.update(form_C=before-start, restore_A=s.t_count()-undo, core=s.t_count()-start)
    s.check_clean()
    return sides


def exact(src, goal, plan):
    # src and goal carry D and P,K in natural ascending coefficient order.
    n = len(src)
    w = [list(range(12*i, 12*i+12)) for i in range(71)]
    out = w[:36]+[w[i ^ 1] for i in range(36, 70)]+w[70:]
    s = j.g.ExactGateSim(j.pack(src.T), n, 37, 852)
    before = s.v.copy()
    frames.inlet(s, w, False)
    pre = s.t_count()
    fw = core(s, w, False, plan)
    frames.outlet(s, out, False)
    j.equal(s, out[:36]+out[36:][::-1], goal.T)
    total = s.t_count()
    assert pre == 858 and total == fw['core'] + 9024
    mid, ops = s.next_mid, s.ops.copy()
    phase = j.ag.phase_probe(s, 852)
    after = s.ops.copy()
    frames.outlet(s, out, True)
    rv = core(s, w, True, plan)
    frames.inlet(s, w, True)
    j.equal(s, w, src.T)
    rec = j.ag.measurement(s, before, phase, ops, mid, n, total, s.t_count()-total, after)
    assert rv == fw and rec['return_T'] == total
    assert rec['failed_values'] == rec['failed_phases'] == rec['unclean_scratch'] == 0
    assert rec['peak_Q'] <= 889
    rec.update(ledger_each_way=fw, plan=list(plan), inlet_T=pre, outlet_T=8166,
               in_sha256=j.sha(src), out_sha256=j.sha(goal))
    print('EXACT', n, fw, rec['peak_Q'], rec['sign_lane_pairs'], flush=True)
    return rec


# Independent all-gap word program. Values are batched along the final axis.
# For words we use the END pair of a block, not the low-word circuit's middle
# pair. This needs larger temporary arrays but also works across genuine gaps.
def band(n, e):
    """Fixed bands of pivot starts. A pivot crossing a cut stands alone."""
    return min(e, max(0, n-4+(N-n) % 4))


def xor_sum(x):
    return np.bitwise_xor.reduce(x, axis=1)


def partial(z, c, base, up, back):
    # Work in descending order for M^-1 or M^T, ascending for M^-T or M.
    # No update to positions below base at this stage.
    e = len(c)-1
    assert c[e].all()
    scale = c[e] if back else inv[c[e]]
    powers = range(z.shape[1]-e)
    for t in (powers if up else reversed(powers)):
        first = max(base, t)
        hi = z[:, e+t]
        if not up:
            hi[:] = mul(hi, scale)
        if first < e+t:
            lo, v = z[:, first:e+t], c[first-t:e]
            if up != back:
                hi ^= xor_sum(mul(lo, v))
            else:
                lo ^= mul(hi[:, None], v)
        if up:
            hi[:] = mul(hi, scale)


def frame_batches(L, ix, e, stop=None, desc=()):
    """Read one *whole* block from the denominator tape, newest first."""
    if e == N:
        yield ix, stop, desc
        return
    for gap, sub in j.groups(j.first(L[2*e+1:, ix])):
        k, part = int(gap)+1, ix[sub]
        n = e+k
        assert n <= N
        m = band(n, e)
        if stop is not None and stop != m:
            yield part, stop, desc
        else:
            yield from frame_batches(L, part, n, m, desc+((e, n),))


def quotient(L, e, n):
    k = n-e
    assert not L[2*e+1:2*e+k].any()
    q = L[2*e+k:2*n+1][::-1]
    assert len(q) == k+1 and q[-1].all()
    return q


def apply_antitriangle(z, q, solve):
    # H(q)_{a,b} = q_{a+b+1}. Column reversal makes it upper triangular.
    k = len(q)-1
    assert z.shape[1] == k
    if not solve:
        z[:] = z[:, ::-1].copy()
    for i in (reversed(range(k)) if solve else range(k)):
        if not solve:
            z[:, i] = mul(z[:, i], q[k])
        if i+1 < k:
            z[:, i] ^= xor_sum(mul(z[:, i+1:], q[k-1:i:-1]))
        if solve:
            z[:, i] = mul(z[:, i], inv[q[k]])
    if solve:
        z[:] = z[:, ::-1].copy()


def accumulate(dst, c, x, transpose):
    """dst += c*x mod X^len(dst), or x += (d/dx)^T dst."""
    for h in range(min(len(c), dst.shape[1])):
        n = min(x.shape[1], dst.shape[1]-h)
        if transpose:
            x[:, :n] ^= mul(c[h], dst[:, h:h+n])
        else:
            dst[:, h:h+n] ^= mul(c[h], x[:, :n])


def jump(L, z, m, desc, transpose):
    # At the current pair (D,E), the deferred sum is D*p + E*q.
    # With D = h E + F, and new quotient f, the next pair of coefficients
    # is (h*p + q + f, p). Apply exactly two final low convolutions.
    if not m:
        return
    e, end = desc[0][0], desc[-1][1]
    assert m <= e < end and len(desc) <= 4
    E, F = L[:m], L[e+1:e+1+m]
    low = z[:, :m]
    width = end-e
    p, q = (np.zeros_like(z[:, :width]) for _ in range(2))
    if not transpose:
        for i, n in reversed(desc):
            h = quotient(L, i, n)
            delta = n-i
            accumulate(q, h, p, False)
            q[:, :delta] ^= z[:, i:n]
            p, q = q, p
        accumulate(low, E, p, False)
        accumulate(low, F, q, False)
    else:
        accumulate(low, E, p, True)
        accumulate(low, F, q, True)
        for i, n in desc:
            h = quotient(L, i, n)
            z[:, i:n] ^= p[:, :n-i]
            accumulate(p, h, q, True)
            p, q = q, p


def down(L, z, back):
    gaps, blocks, ends = Counter(), Counter(), Counter()
    cursor = np.full(L.shape[1], N, np.int32)
    ok = np.ones(len(cursor), bool)
    for n in range(N, 0, -1):
        ids = np.flatnonzero(cursor == n)
        if not len(ids):
            continue
        for deg, sel in j.groups(j.degree(L[n+1:2*n+1, ids])):
            e, ix = int(deg), ids[sel]
            if e < 0:
                continue
            k = n-e
            gaps[k] += len(ix)
            if k != 1:
                ok[ix] = False
            m = band(n, e)
            u, c = L[:n+1, ix], L[n+1:n+e+2, ix]
            assert u[n].all() and c[e].all()
            assert not L[n+e+2:2*n+1, ix].any()
            # This division uses only live inputs, not an external tape.
            for h in reversed(range(k+1)):
                u[e+h] = mul(u[e+h], inv[c[e]])
                u[h:e+h] ^= mul(c[:e], u[e+h])
            part = z[:, :n, ix]
            partial(part, c, m, False, back)
            z[:, :n, ix] = part
            L[:2*n+1, ix] = np.vstack((c, u[:e], L[n+e+2:2*n+1, ix], u[e:][::-1]))
            cursor[ix] = e
            end = ix if e == m else ix[j.degree(u[:e]) < m]
            if len(end):
                for batch, base, desc in frame_batches(L, end, e):
                    assert base == m
                    B, x = L[:, batch], z[:, :, batch]
                    jump(B, x, m, desc, back)
                    for i, previous in desc:
                        apply_antitriangle(x[:, i:previous], quotient(B, i, previous), not back)
                    z[:, :, batch] = x
                    blocks[tuple(n0-i for i, n0 in reversed(desc))] += len(batch)
    for s, ix in j.groups(cursor):
        assert not L[:s, ix].any() and L[s, ix].all()
        assert not L[s+1:2*s+1, ix].any() and not z[:, :s, ix].any()
        ends[int(s)] += int((cursor == s).sum())
    j.eq(j.first(L), cursor)
    return ok, gaps, blocks, ends


def up(L, z, back):
    cursor = j.first(L)
    for e in range(N):
        ids = np.flatnonzero(cursor == e)
        if not len(ids):
            continue
        for batch, m, desc in frame_batches(L, ids, e):
            B, x = L[:, batch], z[:, :, batch]
            jump(B, x, m, desc, not back)
            for i, n in desc:
                c = B[:i+1].copy()
                q = quotient(B, i, n).copy()
                pad = B[2*i+1:i+n].copy()
                u = np.vstack((B[i+1:2*i+1], q))
                # Restore D = h E + F in place, including every leading digit.
                for t in range(n-i+1):
                    u[t:t+i] ^= mul(c[:i], u[i+t])
                    u[i+t] = mul(c[i], u[i+t])
                partial(x[:, :n], c, m, True, back)
                B[:2*n+1] = np.vstack((u, c, pad))
            cursor[batch] = desc[-1][1]
            L[:, batch], z[:, :, batch] = B, x
    assert (cursor == N).all()


def solve(A, B, z, back):
    # 36 denominator words include one slot for the initial A/B digit.
    a = A.copy()
    a[-1] = mul(a[-1], inv[B[-1]])
    a[:-1] ^= mul(B[:-1], a[-1])
    j.eq(a[:-1], j.rem(A, B))
    L = np.vstack((B, a[:-1]))
    info = down(L, z, back)
    up(L, z, back)
    j.eq(L[:N+1], B)
    a[:-1] = L[N+1:] ^ mul(L[:N], a[-1])
    a[-1] = mul(a[-1], L[N])
    j.eq(a, A)
    return info



def words(d, p):
    root, payload = j.ref.sqrt_table[d], j.ref.sqrt_table[p]
    A, B = root[::2], root[1::2]
    T = mul(payload[-1], inv[B[-1]])
    x = np.stack((payload[:34:2] ^ mul(B[:-1], T), payload[1::2]))
    inp = x.copy()
    info = solve(A, B, x, False)
    L = np.empty_like(p)
    L[1:34:2], L[:34:2], L[-1] = x[0], x[1], T
    k = j.apply(d, L)
    # Restart solely from the physical outputs. Check both congruences, too.
    s = np.minimum(j.first(A), j.first(B))
    for index in (0, 1):
        alpha = j.series(B[::-1], x[index], N)[::-1]
        j.eq(j.rem(j.prod(A, alpha), B), inp[index])
        assert (j.degree(alpha) < N-s).all()
    z = j.ref.sqrt_table[k[::-1]]
    high = j.ag.solve(z[:34], root[::-1], 34)
    t = z[-1] ^ np.bitwise_xor.reduce(mul(A[1:], high[1::2]), axis=0)
    y = np.stack((high[1::2], high[::2]))
    rev = solve(A, B, y, True)
    p2 = np.empty_like(p)
    p2[:34:2] = j.sq(y[0] ^ mul(B[:-1], t))
    p2[1::2] = j.sq(y[1])
    p2[-1] = j.sq(mul(B[-1], t))
    j.eq(p, p2)
    j.eq(info[0], rev[0])
    assert info[1:] == rev[1:], (info[1:], rev[1:])
    assert info[3] == Counter(map(int, s)), (info[3], Counter(map(int, s)))
    return L, k, info



def synthetic():
    # Build small Euclidean examples from scratch. No construction state is
    # returned besides the two physical input polynomials and the test label.
    rng = np.random.default_rng(413982)
    sets = {(1,)*r for r in range(N+1)}
    for k in range(2, N+1):
        for start in range(N-k+1):
            sets.add((1,)*start+(k,)+(1,)*(N-k-start))
            sets.add((1,)*start+(k,))
    sets.update({(2,)*8+(1,), (1,)+(2,)*8, (2,1,1)*4, (4,3,2,1,3,4)})
    cases = []
    ordinary = []
    for shape in sorted(sets):
        s = N-sum(shape)
        # One basis for each admissible input, including T.
        count = 2*(N-s)+1
        g = np.zeros((s+1, 1), np.int32)
        g[-1] = rng.integers(1, 4096)
        f = g[:0]
        for k in reversed(shape):
            h = rng.integers(0, 4096, (k+1, 1), dtype=np.int32)
            h[-1] = rng.integers(1, 4096)
            a = j.prod(g, h)
            a[:len(f)] ^= f
            g, f = a, g
        assert len(g) == N+1
        a = mul(g, rng.integers(0, 4096, (1,), dtype=np.int32))
        a[:len(f)] ^= f
        q = np.zeros((71, count), np.int32)
        q[:36:2], q[1:36:2] = a, g
        q[36+2*s:] = np.eye(count, dtype=np.int32)
        q[36::2, -1:] = g
        cases.append(j.sq(q))
        ordinary += [all(k == 1 for k in shape)]*count
    x = np.hstack(cases)
    u = np.flatnonzero(ordinary)
    # Scale both inputs together. Include nontrivial combinations of the two RHS.
    v = np.bitwise_xor.reduce(x[:, u[-35:]], axis=1, keepdims=True)
    family = mul(v, np.arange(1, 4096, dtype=np.int32))
    assert family[35].all()
    return np.hstack((x, family)), np.array(ordinary+[True]*4095), len(sets)


def test_synthetic():
    x, expected, num = synthetic()
    L, k, info = words(x[:36], x[36:])
    j.eq(info[0], expected)
    assert (k[:, -4095:] == k[:, -1:]).all()
    assert set(info[1]) == set(range(1, 18))
    assert set(info[3]) == set(range(18))
    src = x[:, expected].T.astype(np.uint16)
    dst = np.hstack((src[:, :36], k[:, expected].T.astype(np.uint16)))
    rec = dict(shapes=num, basis_columns=x.shape[1]-4095, scales=4095,
               ordinary_columns=len(src), all_stops=True, all_gaps=True, failed=0)
    return src, dst, rec


def histogram(counts):
    return {str(k): int(n) for k, n in sorted(counts.items())}


def all_words():
    rows, p = j.data()
    pth = r9 / 'tmp' / 'dual35-u16.bin'
    reference = j.read(r9 / 'receipts' / 'dual35.json')['VERIFIED']
    expected_hash = reference['fixture_sha256']
    assert j.digest(pth) == expected_hash
    Y = np.memmap(pth, dtype='<u2', mode='r', shape=(103078,35))
    assert all(not x.flags.writeable for x in (rows, p, Y))
    # Keep a packed host copy only of the physical gate inputs and targets.
    src = np.empty((len(rows),71), np.uint16)
    dst = np.empty_like(src)
    cohorts = {}
    start = write = 0
    for name, count in (('historical', 14), ('directed', 664), ('weighted', 102400)):
        old = reference['cohorts'][name]
        steps, blocks, stops = Counter(), Counter(), Counter()
        stop = start+count
        hh = j.Hs('all_D_K', 'dual', 'all_P')
        base = write
        for offset in range(start, stop, 4096):
            sl = slice(offset, min(offset+4096, stop))
            d = rows[sl,:36].T.astype(np.int32)
            val = p[sl].T.astype(np.int32)
            L, k, (ok, gap, pattern, final) = words(d, val)
            j.eq(Y[sl].T, L)
            j.eq(rows[sl,71:].T, k)
            steps.update(gap)
            blocks.update(pattern)
            stops.update(final)
            for h, row in zip(hh.values(), (np.vstack((d,k)), L, val), strict=True):
                h.update(j.canonical_bytes(row))
            slots = slice(write, write+int(ok.sum()))
            src[slots, :36] = d[:, ok].T
            src[slots, 36:] = val[:, ok].T
            dst[slots, :36] = src[slots, :36]
            dst[slots, 36:] = k[:, ok].T
            write = slots.stop
        assert j.hexes(hh) == old['hashes']
        for k, value in steps.items():
            assert old['stats']['gap_'+str(k)] == value
        assert sum(len(k)*v for k, v in blocks.items()) == sum(steps.values())
        assert sum(k*v for k,v in steps.items()) + sum(k*v for k,v in stops.items()) == N*count
        cohorts[name] = dict(rows=count, gates=write-base, words_only=count-write+base,
            gaps=histogram(steps), stops=histogram(stops), hashes=j.hexes(hh),
            blocks={','.join(map(str,k)):int(v) for k,v in sorted(blocks.items())}, failed=0)
        print('WORDS', name, count, 'gate eligible', write-base, steps, flush=True)
        start = stop
    assert start == 103078 and cohorts['weighted']['gates'] >= 100000
    return src[:write], dst[:write], cohorts, expected_hash


def rank_proof():
    # Build every column for the bilinear and transposed maps in the field.
    # This is a linear algebra test and does not stand in for the gate test.
    proof = {}
    for m in (13, 9, 5):
        tensor = np.zeros((m, 2*m, 4), dtype=np.int32)
        direct = np.zeros_like(tensor)
        for side in range(2):
            for i in range(m):
                direct[i, side*m+i, 2*side] = 1
                if i+1 < m:
                    direct[i+1, side*m+i, 2*side+1] = 1
            for t, weights in enumerate(j.table(m+1)):
                x = np.asarray(j.powrow(t, m), np.int32)
                w = np.asarray(weights[:m], np.int32)
                z = mul(w[:, None], x[None, :])
                tensor[:, side*m:side*m+m, 2*side] ^= z
                tensor[:, side*m:side*m+m, 2*side+1] ^= mul(z, t)
        j.eq(tensor, direct)
        # Also check every adjoint column of the fused low map as implemented.
        a = np.eye(2*m, dtype=np.int32).repeat(m, axis=1)
        low = np.tile(np.eye(m, dtype=np.int32), 2*m)
        adjoint = np.bitwise_xor.reduce(mul(tensor[:, :, :, None], np.eye(m, dtype=np.int32)[:, None, None, :]), axis=0)
        z = np.zeros((2, 2, 2*m*m), np.int32)
        y = np.stack((low, low))
        for i in range(2):
            test = np.zeros((2, 2, 2*m*m), np.int32)
            accumulate(y, a[i*m:(i+1)*m], test, True)
            z[i] = test[0]
        j.eq(z.reshape(4, 2*m, m), adjoint.transpose(1,0,2))
        proof[str(m)] = dict(input_flattening=2*m, generic_products=2*(m+1),
            bilinear_basis=8*m, adjoint_basis=2*m*m,
            tensor_sha256=hashlib.sha256(tensor.astype('<u2').tobytes()).hexdigest(),
            rhs_controls_per_row=4, extra_denominator_per_traversal=1,
            saved_per_traversal=4*m-13)
    return proof


def main():
    proof = rank_proof()
    toy_src, toy_dst, synthetic_record = test_synthetic()
    print('SYNTHETIC', synthetic_record, flush=True)
    src, dst, cohorts, digest = all_words()
    # Test the same connected circuit with public 4,4,4,1,... and its exact
    # one-pivot control. There is no branch selected by a test vector here.
    both_src = np.vstack((src, toy_src))
    both_dst = np.vstack((dst, toy_dst))
    del src, dst, toy_src, toy_dst
    fused = exact(both_src, both_dst, FUSE)
    control = exact(both_src, both_dst, (1,)*N)
    assert fused['in_sha256'] == control['in_sha256']
    assert fused['out_sha256'] == control['out_sha256']
    saving = sum(v['saved_per_traversal'] for v in proof.values())
    assert saving == 69
    assert control['forward_T']-fused['forward_T'] == 2*42*saving
    core_T = 2*fused['ledger_each_way']['core']
    dp_T = 2*fused['forward_T']
    assert dp_T-core_T == 18048
    covered = sum(c['gates'] for c in cohorts.values())
    assert covered+synthetic_record['ordinary_columns'] == len(both_src)
    verified = dict(license='Apache-2.0', benchmark='Fixed DQI paired terminal over GF(4096)',
        words='D,P to D,K and back, arbitrary degree gaps, all 103078 reference rows',
        cohorts=cohorts, dual_fixture_sha256=digest, synthetic=synthetic_record,
        rank_certificates=proof,
        gates='Connected physical D,P to D,K, phase and inverse. Unit Euclidean pivots and any monomial stopping order. All larger gaps are word-only.',
        eligible_fixture_rows=covered, excluded_from_gates=103078-covered,
        fused=fused, control=control, local_core_both_T=core_T, local_connected_both_T=dp_T,
        local_matched_delta_both_T=4*42*saving, failed=0)
    missing = ['coherent selection and execution of gaps above one',
               'upstream tape and longer jumps', 'scan, whole-circuit phase and score']
    projected = dict(build=False, net_saving=None, new_score=None, full_Q=None, full_T=None,
                     missing=missing, remaining_if_same_scan_285B_exclusive_T=139803.425-core_T)
    handoff = dict(track='max_fuse', run=r'python -I -B ..\guard.py check.py',
        scope=verified['gates'], words=103078, gate_rows=covered,
        weighted_gate_rows=cohorts['weighted']['gates'], synthetic=synthetic_record,
        core_both_T=core_T, connected_both_T=dp_T, peak_Q=fused['peak_Q'],
        local_matched_delta_both_T=4*42*saving, missing=missing,
        build=False, net_saving=None, new_score=None)
    for path, obj in [('receipt.json', dict(VERIFIED=verified, PROJECTED=projected)),
                      ('handoff.json', handoff)]:
        Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False,
                                         sort_keys=True)+'\n', encoding='utf-8')
    print('RESULT', handoff, flush=True)


if __name__ == '__main__':
    main()
