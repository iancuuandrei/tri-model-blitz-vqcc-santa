# SPDX-License-Identifier: Apache-2.0
r"""Only the fixed public VQCC DQI bounded-distance task. Word experiment.
Run from max_foldjet using python -I -B ..\guard.py check.py.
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
R13 = LAB / 'free_width_arch_13' / 'receipts'
sys.path.insert(0, str(LAB / 'free_width_arch_11' / 'chair'))
import fold as j

N, K, Z = 35, 2048, np.int32
mul, sq, inv = j.mul, j.sq, j.I
kap = mul(K, np.arange(4096, dtype=Z))


def zero(*shape):
    return np.zeros(shape, Z)


def equal(x, y):
    if not np.array_equal(x, y):
        raise AssertionError((x.shape, y.shape, np.argwhere(x != y)[:4].tolist()))


def partition(keys):
    for k in np.unique(keys):
        yield int(k), np.flatnonzero(keys == k)


def rev(x):
    return np.stack((x[..., 0, :] ^ x[..., 1, :], x[..., 1, :]), axis=-2)


def times(x, y):
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    ac = mul(a, c)
    return np.stack((ac ^ kap[mul(b, d)], ac ^ mul(a ^ b, c ^ d)), axis=-2)


def square(x):
    r = sq(x[..., 1, :])
    return np.stack((sq(x[..., 0, :]) ^ kap[r], r), axis=-2)


def reciprocal(x, allow_zero=False):
    a, b = x
    n = sq(a) ^ mul(a, b) ^ kap[sq(b)]
    assert allow_zero or n.all()
    return mul(rev(x), inv[n])


def prod(x, y):
    z = zero(len(x)+len(y)-1, *x.shape[1:])
    for i, v in enumerate(x):
        z[i:i+len(y)] ^= times(v, y)
    return z


def linear(m, x):
    y = zero(len(m), x.shape[1])
    for i, row in enumerate(m):
        p = np.flatnonzero(row)
        if len(p):
            y[i] = np.bitwise_xor.reduce(mul(row[p, None], x[p]), axis=0)
    return y


def gauss(m):
    n = len(m)
    y = np.column_stack((m, np.eye(n, dtype=Z)))
    for i in range(n):
        k = i + np.flatnonzero(y[i:, i])[0]
        y[[i, k]] = y[[k, i]]
        y[i] = mul(y[i], inv[y[i, i]])
        v = y[:, i].copy()
        v[i] = 0
        y ^= mul(v[:, None], y[i])
    equal(y[:, :n], np.eye(n, dtype=Z))
    return y[:, n:]


@cache
def chart(n, weight):
    # q^i (a+bX) times (1+t)^weight. X=theta+t/(1+t), q=t/(1+t)^2.
    h = zero(2*n, 2*n)
    for i in range(n):
        k = weight-2*i
        for r in range(n-i):
            if r & k == r:
                h[2*(r+i), 2*i] = h[2*(r+i)+1, 2*i+1] = 1
            if r and (r-1) & (k-1) == r-1:
                h[2*(r+i), 2*i+1] = 1
    assert np.diag(h).all() and not np.triu(h, 1).any()
    return h, gauss(h)


def by_q(x):
    # Ordinary coefficients -> q-power coordinates.
    v = x.copy()
    for lo in range(0, len(x), 2):
        for i in range(len(x)-1, lo+1, -1):
            v[i-2] ^= kap[v[i]]
            v[i-1] ^= v[i]
    return v


@cache
def inputs():
    q = np.ones(1, Z)
    for _ in range(N):
        q = np.pad(q, (2, 0)) ^ np.pad(q, (1, 1)) ^ np.pad(kap[q], (0, 2))
    h = zero(70, 70)
    for i in range(70):
        h[i, :70-i] = q[i+1:]
    basis = linear(chart(N, -1)[0], by_q(h))
    other = gauss(basis)
    equal(linear(other, basis), np.eye(70, dtype=Z))
    return basis, other


def pair(s, undo=False):
    # Exact first pair of R13, including both zero cases.
    a = s[0]
    u = reciprocal(a, True)
    factor = square(a if undo else u)
    factor[0] ^= ~a.any(0)
    if undo:
        b = times(reciprocal(factor), reciprocal(s[1], True) ^ rev(a))
    else:
        b = reciprocal(times(factor, s[1]) ^ rev(u), True)
    return np.stack((u, b))


def trial(s):
    # A bad pivot is a predicate on the input. No failed probe is committed.
    a, b = pair(s[:2])
    c = reciprocal(times(square(b), times(square(a), s[2] ^ times(a, square(s[1]))))
                   ^ rev(b), True)
    return np.stack((a, b, c))


def raw3(d):
    u, v = pair(d[:2], True)
    a, b, c = d
    w = times(square(reciprocal(times(a, b))), reciprocal(c) ^ rev(b)) ^ times(a, square(v))
    return np.stack((u, v, w))


def polynomials(s, d):
    # Z = F P + D, W = t G P + B, P=S[3:], F B+t G D=1.
    units = [np.stack((v, rev(v))) for v in d]
    g = prod(units[0], units[1])
    g[1, 0] ^= 1
    f = prod(g, units[2])
    f[1:3] ^= units[0]
    tg = np.concatenate((zero(1, *g.shape[1:]), g))
    bottom = prod(f, s)[3:]
    top = prod(tg, s)[3:]
    det = prod(f, top) ^ prod(tg, bottom)
    det[0, 0] ^= 1
    assert not det.any()
    return tg, top, f, bottom


def idx_matrix(frame, cols):
    return tuple(x[..., cols] for x in frame)


def zero_run(x):
    if not len(x):
        return zero(x.shape[-1])
    hit = x.any(axis=1)
    return np.where(hit.any(0), hit.argmax(0), len(x))


def check_order(p, mat):
    # Read just one potential denominator coefficient at a time.
    _, _, f, d = mat
    e = zero(p.shape[-1])
    for i in range(len(p)):
        sel = np.flatnonzero(e == i)
        if not len(sel):
            break
        w = min(i+1, len(f))
        term = times(f[:w, :, sel], p[i+1-w:i+1, :, sel][::-1])
        y = np.bitwise_xor.reduce(term, axis=0)
        if i < len(d):
            y ^= d[i, :, sel].T
        e[sel] += ~y.any(0)
    return e


def jump(prefix, mat, back=False):
    # Neither a tail nor a stored jump flag is needed. The e discarded
    # coefficients are the unique truncation D/F known from the heads.
    if not len(prefix):
        return mat
    tg, b, f, d = mat
    e = len(prefix)
    fi = reciprocal(f[0])
    z = d.copy()
    v = zero(e+3, *f.shape[1:])
    v[:3] = b
    for i in range(e):
        w = times(fi, z[0])
        prefix[i] ^= w
        v[i:i+4] ^= times(tg, w)
        z = np.concatenate((z[1:], zero(1, *f.shape[1:]))) ^ times(f[1:], w)
    if not back:
        assert not prefix.any()
    a = np.concatenate((zero(e, *tg.shape[1:]), tg))
    det = prod(f, v) ^ prod(a, z)
    det[0, 0] ^= 1
    assert not det.any()
    return a, v, f, z


def scalar(width):
    p = zero(1, 2, width)
    one = p.copy()
    one[0, 0] = 1
    return p, one, one, p


def coded(v, e, back=False):
    # In forward direction v starts at the nonzero position of a q block.
    k = e+1
    if back and e:
        v[:k] = linear(chart(k, 2*k-1)[0], v[:k].reshape(2*k, -1)).reshape(k, 2, -1)
    q = min(k, len(v)-k)
    if q:
        v[k:k+q] ^= rev(v[:k][::-1][:q])
    if not back and e:
        v[:k] = linear(chart(k, 2*k-1)[1], v[:k].reshape(2*k, -1)).reshape(k, 2, -1)
    assert v[0].any(0).all()


def sparse_add(y, coeff, squares, start=0):
    # XOR coeff(t) times a polynomial of squares in t^2, truncated to len(y).
    for j in range(start, min(len(coeff), len(y))):
        k = (len(y)-1-j)//2+1
        y[j::2] ^= times(coeff[j], squares[:k])


def seed(x, frame, backwards=False):
    # X -> T= (X + ac X^2 + bd) / z^2. The slots i>0 have diagonal 1/z^2.
    # x0 -> 1/(c0*z), z=c0*x0+d0. Neither numerator nor denominator jet
    # is live separately. The snapshots below batch descending shears.
    a, b, c, d = frame
    n = len(x)
    c0 = c[0]
    assert not a[0].any()
    ac = prod(a, c)
    bd = prod(b, d)
    if not backwards:
        z = times(c0, x[0]) ^ d[0]
        u0 = reciprocal(times(c0, z))
        count = n//2
        if count:
            sparse_add(x, ac, square(x[:count]), 1)
        w = min(len(bd), n)
        x[1:w] ^= bd[1:w]
        x[1:] = times(x[1:], square(times(c0, u0)))
        x[0] = u0
    else:
        z = reciprocal(times(c0, x[0]))
        x[0] = times(reciprocal(c0), z ^ d[0])
        x[1:] = times(x[1:], square(z))
        w = min(len(bd), n)
        x[1:w] ^= bd[1:w]
        # At time i, x[i] has already been restored.
        for i in range(n//2):
            k = min(len(ac), n-2*i)
            x[2*i+1:2*i+k] ^= times(ac[1:k], square(x[i]))
    return z


def low_chart(t, az, cz, undo=False):
    """T[0] survives. T[1:j+1] <-> lambda[1:j+1], no second prefix.

    r=z c T + z a r^2 has r0=1. At Euler pivot i the coefficients
    1..i-1 of the residual vanish, stored in the same slots as factors.
    All vectorized writes below have a triangular scalar order.
    """
    top = len(t)-1
    if not undo:
        # Descending for z*c, with the r0 term of z*a*r^2 injected.
        for stop in range(top, 0, -4):
            lo = max(1, stop-3)
            block = times(cz[0], t[lo:stop+1])
            for i in range(1, min(len(cz), stop+1)):
                l = max(i, lo)
                block[l-lo:] ^= times(cz[i], t[l-i:stop+1-i])
            u = min(stop+1, len(az))
            if u > lo:
                block[:u-lo] ^= az[lo:u]
            t[lo:stop+1] = block
        for i in range(1, (top+1)//2):
            h = min(len(az), top+1-2*i)
            if h > 1:
                t[2*i+1:2*i+h] ^= times(az[1:h], square(t[i]))
        for i in range(1, top//2+1):
            t[2*i:] ^= times(t[i], t[i:top+1-i])
    else:
        for i in range(top//2, 0, -1):
            for lo in range(2*i, top+1, i):
                h = min(lo+i, top+1)
                t[lo:h] ^= times(t[i], t[lo-i:h-i])
        for i in range((top+1)//2-1, 0, -1):
            h = min(len(az), top+1-2*i)
            if h > 1:
                t[2*i+1:2*i+h] ^= times(az[1:h], square(t[i]))
        u = min(top+1, len(az))
        if u > 1:
            t[1:u] ^= az[1:u]
        # The constant stays in the tape and is exactly 1/(z*c0).
        diag = t[0]
        for i in range(1, top+1):
            h = min(i, len(cz)-1)
            if h:
                t[i] ^= np.bitwise_xor.reduce(times(cz[1:h+1], t[i-h:i][::-1]), axis=0)
            t[i] = times(diag, t[i])


def shear(t, pivot, j0, backwards):
    k = 2*j0
    scale = square(pivot)
    if backwards:
        for lo in range(k, len(t), k):
            hi = min(len(t), lo+k)
            t[lo:hi] ^= times(scale, t[lo-k:hi-k])
    else:
        t[k:] ^= times(scale, t[:-k])


@cache
def bands(n, high=None):
    """Minimum conditional 42 T rank count for bands with at most one overlapping coefficient.
    This optimizes the structural proxy with all controller work hidden.
    """
    if high is None:
        high = (n-1)//2
    if not high:
        return 0, ()
    options = []
    for low in range((high+1)//2, high+1):
        assert 2*low >= high
        sub, rest = bands(n, low-1)
        cost = max(0, 2*(n-2*low)-3)
        options.append((cost+sub, ((low, high),)+rest))
    return min(options)


def packed(t, az, cz, backwards, watch):
    """Execute the factor chain one interval [lo,hi] at a time.
    The transformed prefix lives in the data slots. Only a pivot whose
    own slot will be needed by the border is explicitly copied.
    """
    n = len(t)
    _, sections = bands(n)
    for lo, hi in (reversed(sections) if backwards else sections):
        assert 2*lo >= hi
        pre = t[:hi+1]
        low_chart(pre, az, cz)
        if watch:
            watch(('payload' if backwards else 'pack')+str(hi), t)
            if backwards:
                watch('last'+str(hi), t)
        for i in (range(lo, hi+1) if backwards else range(hi, lo-1, -1)):
            a = 2*i
            stop = min(hi, n-a-1)
            assert 0 <= stop <= hi <= a
            touch = int(a == hi)
            pin = pre[i].copy() if i <= stop else pre[i]
            if not backwards:
                if n-hi-1 > a:
                    shear(t[hi+1:], pin, i, False)
                if watch:
                    watch('high'+str(i), t)
            # At 2*i == hi, lambda_hi encodes the one overlapping slot.
            # Its change is z*c0*T0 * lambda_i^2 = lambda_i^2.
            if backwards and touch:
                pre[hi] ^= square(pin)
            if stop:
                low_chart(t[:stop+1], az, cz, True)
            if watch:
                watch('border_in'+str(i), t)
            t[a+touch:a+stop+1] ^= times(square(pin), t[touch:stop+1])
            if watch:
                watch('border_out'+str(i), t)
            if stop:
                low_chart(t[:stop+1], az, cz)
            if not backwards and touch:
                pre[hi] ^= square(pin)
            if backwards:
                if watch:
                    watch('undo_high'+str(i), t)
                if n-hi-1 > a:
                    shear(t[hi+1:], pin, i, True)
            if i <= stop:
                pin ^= pre[i]
                assert not pin.any()
            if watch:
                watch('clock'+str(i), t)
        if watch and not backwards:
            watch('payload'+str(hi), t)
        low_chart(pre, az, cz, True)
        if watch:
            watch('band'+str(hi), t)


def transform(t, frame, backwards=False, watch=None, literal=False):
    """Only X on entry, only U on exit. Reverse requires no forward pivots.

    On reference batches a shared evaluation of each prefix is allowed in
    the classical simulator. literal=True executes compute, copy, inverse,
    shear, compute, clear, inverse in the one-prefix schedule.
    """
    a, _, c, _ = frame
    k = (len(t)-1)//2
    if not backwards:
        z = seed(t, frame)
        if watch:
            watch('seed', t)
    else:
        z = reciprocal(times(c[0], t[0]))
        if watch:
            watch('output', t)
    if k:
        az, cz = times(z, a), times(z, c)
        if literal == "packed":
            packed(t, az, cz, backwards, watch)
            if backwards:
                seed(t, frame, True)
            return
        if not literal:
            partial = t[:k+1].copy()
            if not backwards:
                low_chart(partial, az, cz)
            else:
                # Independent check. The first k positive coefficients of
                # z(cU+a) determine exactly the same Euler factors. Divide
                # the residual by 1+lambda_i*t^i, leaving slot i as a pivot.
                partial[:] = prod(cz, t[:k+1])[:k+1]
                h = min(k+1, len(az))
                partial[:h] ^= az[:h]
                assert (partial[0, 0] == 1).all() and not partial[0, 1].any()
                for i in range(1, (k+1)//2):
                    for lo in range(2*i+1, k+1, i):
                        end = min(k+1, lo+i)
                        partial[lo:end] ^= times(partial[i], partial[lo-i:end-i])
        for i in (range(1, k+1) if backwards else range(k, 0, -1)):
            if literal:
                original = t[:i+1].copy()
                low_chart(t[:i+1], az, cz)
                if watch:
                    watch('read'+str(i), t)
                pin = t[i].copy()
                low_chart(t[:i+1], az, cz, True)
                equal(original, t[:i+1])
                if watch:
                    watch('ready'+str(i), t)
            else:
                pin = partial[i]
            shear(t, pin, i, backwards)
            if literal:
                if watch:
                    watch('shear'+str(i), t)
                low_chart(t[:i+1], az, cz)
                if watch:
                    watch('clear'+str(i), t)
                pin ^= t[i]
                assert not pin.any()
                low_chart(t[:i+1], az, cz, True)
                equal(original, t[:i+1])
                if watch:
                    watch('exit'+str(i), t)
    if backwards:
        seed(t, frame, True)


def forward(moments, literal=False, snap=None):
    lanes = moments.shape[1]
    tape = linear(inputs()[0], moments).reshape(N, 2, lanes)
    pos = zero(lanes)
    mixed = np.zeros(lanes, bool)
    counts = Counter()
    spans = Counter()
    if snap:
        snap('start', tape)
    for k in range(N):
        active = np.flatnonzero(pos == k)
        if not len(active):
            continue
        if k+3 <= N:
            tr = tape[k:k+3, :, active]
            tests = trial(tr)
            # All three simple heads iff no trial pivot is zero.
            ok = tests.any(axis=1).all(axis=0)
            pick = active[ok]
            active = active[~ok]
            if len(pick):
                d = tests[..., ok]
                raw = tr[..., ok]
                tape[k:k+3, :, pick] = d
                if k == 0:
                    tape[:2, :, pick] = raw[:2]
                    mixed[pick] = True
                spans[1] += 3*len(pick)
                mat = polynomials(raw, d)
                tail = tape[k+3:, :, pick]
                for e, sel in partition(check_order(tail, mat)):
                    ids = pick[sel]
                    temp = tail[..., sel]
                    # Positions with valuation e are forced and become zeros.
                    a = jump(temp[:e], idx_matrix(mat, sel))
                    if e == len(tail):
                        pos[ids] = k+3
                        counts['stop_after_three'] += len(ids)
                    else:
                        h = 2*e+1
                        assert h <= len(tail)
                        def watch(label, state):
                            assert len(ids) == lanes and e == 0
                            tape[k+3:] = state
                            snap(str(k)+'/'+label, tape)
                        transform(temp[e:], a, watch=watch if snap else None, literal=literal)
                        coded(temp[e:], e)
                        counts['quad'] += len(ids)
                        if e:
                            counts['jump_fourth'] += len(ids)
                        spans[h] += len(ids)
                        pos[ids] = k+3+h
                    tape[k+3:, :, ids] = temp
                if snap:
                    snap(str(k)+'/group', tape)
        if not len(active):
            continue
        tail = tape[k:, :, active]
        for e, sel in partition(zero_run(tail)):
            if e == N-k:
                continue
            h = 2*e+1
            assert h <= N-k
            ids = active[sel]
            t = tail[e:, :, sel]
            transform(t, scalar(len(ids)), literal=literal)
            coded(t, e)
            spans[h] += len(ids)
            counts['single'] += len(ids)
            tape[k+e:, :, ids] = t
            pos[ids] += h
    # For exceptional starts only, undo the R13 pair before the handoff.
    alt = np.flatnonzero(~mixed)
    if len(alt):
        tape[:2, :, alt] = pair(tape[:2, :, alt], True)
    for m, ids in partition(pos):
        if m >= 2:
            assert not tape[m:, :, ids].any()
    return tape, pos, counts, spans


def decode_walk(q):
    """Parse only the q tape. This is host routing, not a gate schedule."""
    lanes = q.shape[-1]
    cursor = zero(lanes)
    events = []
    for k in range(N):
        ids = np.flatnonzero(cursor == k)
        if not len(ids):
            continue
        tri = (q[k:k+3, :, ids].any(1).all(0) if k+3 <= N else np.zeros(len(ids), bool))
        for tag, sel in partition(tri.astype(Z)):
            start = k+tag*3
            sub = ids[sel]
            for e, columns in partition(zero_run(q[start:, :, sub])):
                idx = sub[columns]
                done = e == N-start
                if not done:
                    assert 2*e+1 <= N-start
                if tag or not done:
                    events.append((k, bool(tag), e, done, idx))
                    cursor[idx] = start+(0 if done else 2*e+1)
    return events, cursor


def backward(mixed, literal=False, snap=None):
    # Only the promised mixed tape enters. The degree, group transitions,
    # pivots and jump lengths are not supplied by the forward routine.
    q = mixed.copy()
    q[:2] = pair(q[:2])
    events, size = decode_walk(q)
    tri0 = np.flatnonzero(q[:3].any(1).all(0))
    if len(tri0):
        q[:2, :, tri0] = pair(q[:2, :, tri0], True)
    stats, hist = Counter(), Counter()
    for k, tri, e, stopped, ids in reversed(events):
        if snap:
            snap(str(k)+'/group', q)
        start = k+3*int(tri)
        y = q[start:, :, ids]
        if tri:
            d = q[k:start, :, ids]
            if k == 0:
                d[:2] = pair(d[:2])
            raw = raw3(d)
            mat = polynomials(raw, d)
            assert not y[:e].any()
            frame = jump(y[:e], mat, True)
            hist[1] += 3*len(ids)
            if stopped:
                stats['stop_after_three'] += len(ids)
            else:
                stats['quad'] += len(ids)
                if e:
                    stats['jump_fourth'] += len(ids)
        else:
            assert not stopped
            frame = scalar(len(ids))
            stats['single'] += len(ids)
        if not stopped:
            def watch(label, state):
                assert len(ids) == q.shape[-1] and e == 0
                q[start:] = state
                snap(str(k)+'/'+label, q)
            coded(y[e:], e, True)
            transform(y[e:], frame, True, watch if snap else None, literal)
            hist[2*e+1] += len(ids)
        if tri:
            q[k:start, :, ids] = raw
        q[start:, :, ids] = y
    if snap:
        snap('start', q)
    return linear(inputs()[1], q.reshape(70, -1)), size, stats, hist


def digest(a):
    x = a.reshape(-1, a.shape[-1])
    return hashlib.sha256(j.canonical_bytes(x)).hexdigest()


def fixed_moments(roots, amplitudes):
    w = mul(roots, amplitudes)
    s = zero(70, w.shape[-1])
    for i in range(70):
        s[i] = np.bitwise_xor.reduce(w, 0)
        w = mul(w, roots)
    return s


def synthetic():
    # R13 odd.py independent cases. For m roots use q^{-k}/D' weights.
    out = []
    for m in range(1, N+1):
        roots = np.arange(1, m+1, dtype=Z)[:, None]
        dif = roots ^ roots.T
        dif[np.arange(m), np.arange(m)] = 1
        slope = np.ones_like(roots)
        for d in dif.T:
            slope = mul(slope, d[:, None])
        q = sq(roots) ^ roots ^ K
        powers = [np.ones_like(roots)]
        for _ in range(N):
            powers.append(mul(powers[-1], q))
        factors = np.hstack([powers[h] for e in range((m+1)//2) for h in (35-e, 36-m+e)])
        amps = inv[mul(mul(slope, roots), factors)]
        out.append(fixed_moments(roots, amps))
    return np.hstack(out)


def missed():
    records = json.loads((R13/'distribution.json').read_text('utf-8'))['VERIFIED']['examples']
    return np.hstack([fixed_moments(np.asarray(v['roots'], Z)[:, None],
                                   np.asarray(v['amplitudes'], Z)[:, None]) for v in records])


def summary(c):
    return {str(k): int(c[k]) for k in sorted(c, key=str)}


def cohort(name, raw, expected, literal=False, mixed_port=None):
    hashes = {k:hashlib.sha256() for k in ('raw', 'mixed', 'tape', 'restored')}
    counts, hist, degrees = Counter(), Counter(), Counter()
    regular = []
    accepted = 0
    for lo in range(0, len(raw), 2048):
        batch = raw[lo:lo+2048, :70].T.astype(Z)
        mix, stop, st, h = forward(batch, literal)
        restored, size, recovered, rh = backward(mix, literal)
        equal(size, stop)
        equal(restored, batch)
        assert st == recovered and h == rh
        equal(mix[:2].reshape(4, -1), linear(inputs()[0][:4], batch))
        tape = mix.copy()
        tape[:2] = pair(mix[:2])
        for key, x in [('raw', batch), ('mixed', mix), ('tape', tape), ('restored', restored)]:
            hashes[key].update(j.canonical_bytes(x.reshape(70, -1)))
        if mixed_port is not None:
            simple = tape.any(axis=1).sum(axis=0) == size
            accepted += int(simple.sum())
            mixed_port.update(j.canonical_bytes(mix.reshape(70, -1)[:, simple]))
        counts.update(st)
        hist.update(h)
        degrees.update(map(int, size))
        regular.extend(map(int, lo + np.flatnonzero(tape.any(1).all(0))))
    if mixed_port is not None:
        assert accepted == len(raw)-expected['counts']['extended']
    result = {k:v.hexdigest() for k, v in hashes.items()}
    assert result['raw'] == result['restored']
    assert expected['counts']['rows'] == len(raw)
    for k in ('raw', 'tape', 'restored'):
        assert expected['hashes'][k] == result[k], (name, k, expected['hashes'][k], result[k])
    assert expected['histogram'] == summary(hist)
    assert sum(k*v for k,v in degrees.items()) == sum(k*v for k,v in hist.items())
    print('VERIFIED', name, len(raw), summary(counts), 'regular', len(regular), flush=True)
    return dict(rows=len(raw), sha256=result, schedule=summary(counts), spans=summary(hist),
                degrees=summary(degrees), r13_mixed_rows=accepted, mode='literal' if literal else 'batched prefix evaluation',
                r13_raw_tape_restored_sha_match=True, head_mismatches=0, inverse_mismatches=0,
                reverse_histogram_mismatches=0, full_simple=len(regular)), regular


def binary(x):
    # One packed column per binary function. The low twelve bits are live.
    u = np.ascontiguousarray(x.reshape(70, -1), dtype='<u2')
    b = np.unpackbits(u.view(np.uint8).reshape(70, -1, 2), axis=-1, bitorder='little')
    a = np.packbits(b[:, :, :12].transpose(0, 2, 1), axis=-1, bitorder='little')
    return tuple(int.from_bytes(v, 'little') for v in a.reshape(840, -1))


def add_rank(base, values):
    n = 0
    for v in values:
        while v:
            i = v.bit_length()-1
            if not base[i]:
                base[i] = v
                n += 1
                break
            v ^= base[i]
    return n


class Cuts:
    """Trace full live tape on the regular sample. The reverse compares all
    data words at the same cuts. Field controls are never counted as free
    quantum registers. Each projected bound permits 37 extra arbitrary bits.
    """
    def __init__(self, width):
        self.width = width
        self.labels, self.at = [], []
        self.bits, self.rk, self.edges, self.spans = {}, {}, {}, {}
        self.visits = 0

    def record(self, name, x):
        key = digest(x)
        if key not in self.bits:
            self.bits[key] = binary(x)
        self.at.append(key)
        self.labels.append(name)

    def verify(self, name, x):
        self.visits += 1
        assert digest(x) == self.at[-self.visits], (name, self.labels[-self.visits])

    def basis(self, key):
        if key not in self.spans:
            if len(self.spans) >= 16:
                self.spans.pop(next(iter(self.spans)))
            v = [0]*self.width
            rank = add_rank(v, [(1 << self.width)-1]) + add_rank(v, self.bits[key])
            if key in self.rk:
                assert rank == self.rk[key]
            self.spans[key], self.rk[key] = v, rank
        return self.spans[key]

    def edge(self, i, j0):
        a, b = self.at[i], self.at[j0]
        if a == b:
            return 0, 0
        key = tuple(sorted((a, b)))
        if key not in self.edges:
            if b in self.spans and a not in self.spans:
                a, b = b, a
            space = self.basis(a).copy()
            delta = [y for x,y in zip(self.bits[a], self.bits[b]) if x != y]
            add = add_rank(space, delta)
            if b not in self.rk:
                if add == len(delta) and self.rk[a] == 841:
                    # Unchanged rows and all the replaced rows are independent.
                    self.rk[b] = 841
                else:
                    self.basis(b)
            self.edges[key] = self.rk[a]+add
        joint = self.edges[key]
        return joint-self.rk[self.at[i]], joint-self.rk[self.at[j0]]

    def tabulate(self):
        grouped = any('/pack' in label for label in self.labels)
        names = (('detailed', 'unpack_each_band', 'retain_prefix', 'touch_bands', 'groups')
                 if grouped else ('literal', 'one_lookup', 'shifts', 'dyadic', 'seed', 'groups'))
        paths = {k:[] for k in names}
        for index, label in enumerate(self.labels):
            suffix = label.split('/')[-1]
            close = suffix in ('start', 'group')
            ready = close or suffix == 'seed'
            if grouped:
                stable = ready or suffix.startswith('band')
                pack = suffix.startswith('pack')
                keep = [True, stable or pack or suffix.startswith('payload'),
                        close or pack, stable, close]
            else:
                shift = suffix.startswith('shear')
                coarse = shift and (int(suffix[5:]) & (int(suffix[5:])-1)) == 0
                keep = [True, ready or shift or suffix.startswith(('read', 'ready')),
                        ready or shift, ready or coarse, ready, close]
            for p, hit in zip(paths.values(), keep):
                if hit:
                    p.append(index)
        tab = {}
        for tag, path in paths.items():
            items = [[i,j0,*self.edge(i,j0)] for i,j0 in zip(path, path[1:])]
            ans = dict(intervals=len(items), edges_i_j_newForward_newReturn=items)
            for price, width, name in [(1,1,'rank_T'), (42,12,'word_T')]:
                for spare in (0,37):
                    totals = [price*sum((max(0, item[u]-spare)+width-1)//width for item in items)
                              for u in (2,3)]
                    ans[name+'_spare'+str(spare)] = totals+[sum(totals)]
            tab[tag] = ans
        return dict(sample_rows=self.width, states=len(self.at), reverse_matches=self.visits,
                    names=self.labels, ranks_including_one=[self.rk[h] for h in self.at],
                    minimum_full_rank=min(self.rk.values()), paths=tab)

def regular_ledger():
    rows = []
    for n in range(32, 0, -4):
        h = (n-1)//2
        n_c = n_a = n_l = taps = sqs = 0
        for k in range(1, h+1):
            n_c += sum(1+min(i, 3) for i in range(1,k+1))
            n_a += sum(min(3,k-2*i) for i in range(1, (k+1)//2))
            n_l += sum(k-2*i for i in range(1, k//2+1))
            sqs += k//2
            taps += n-2*k
        row = dict(n=n, factors=h, taps_E=taps,
                   prefix_c_E=4*n_c, prefix_a_E=4*n_a, prefix_product_E=4*n_l,
                   self_squares=4*sqs, undo_inverses_E=0,
                   subtotal_E=taps+4*(n_c+n_a+n_l))
        rows.append(row)
    totals = {k:sum(r[k] for r in rows) for k in rows[0] if k != 'n'}
    assert totals['taps_E'] == 744 and totals['factors'] == 64
    return dict(group=rows, per_direction=totals, both={k:2*v for k,v in totals.items()},
                scope='literal factor stages starting with az and cz available, excluding seed, controls, frames and all other costs')


def chart_count(h):
    if not h:
        return np.zeros(5, np.int64)
    c = sum(1+min(i, 3) for i in range(1, h+1))
    a = sum(min(3, h-2*i) for i in range(1, (h+1)//2))
    p = sum(h-2*i for i in range(1, h//2+1))
    return np.array([2*c, 2*a, 2*p, 2*(h//2), 0], np.int64)


def grouped_ledger():
    rows = []
    for n in range(32, 0, -4):
        price, intervals = bands(n)
        total = np.zeros(5, np.int64)
        taps = pins = edges = 0
        for lo, hi in intervals:
            total += chart_count(hi)
            for i in range(lo, hi+1):
                stop = min(hi, n-1-2*i)
                total += chart_count(stop)
                taps += n-2*i-int(hi == 2*i)
                edges += int(hi == 2*i)
                pins += int(stop >= i)
        c, a, p, squares, inverses = map(int, total)
        rows.append(dict(n=n, bands=intervals, blocks=len(intervals), taps_E=taps,
                         linear_edge=edges, pin_copies=pins, prefix_c_E=c, prefix_a_E=a, prefix_product_E=p,
                         self_squares=squares, undo_inverses_E=inverses, subtotal_E=taps+c+a+p,
                         optimistic_payload_words=price))
    totals = {k:sum(r[k] for r in rows) for k in rows[0] if k not in ('n', 'bands')}
    assert totals['taps_E']+totals['linear_edge'] == 744
    return dict(group=rows, per_direction=totals, both={k:2*v for k,v in totals.items()},
                scope='band stages allowing 2*lo=hi with az,cz supplied, other work excluded')


def witness(sample, ids, mode=True):
    c = Cuts(len(ids))
    mix, m, st, _ = forward(sample, mode, c.record)
    assert (m == N).all() and st == Counter(quad=8*len(ids), stop_after_three=len(ids))
    out, n, _, _ = backward(mix, mode, c.verify)
    equal(out, sample)
    equal(n, m)
    assert c.visits == len(c.at)
    fast = forward(sample)[0]
    equal(mix, fast)
    equal(backward(fast)[0], sample)
    print('VERIFIED reverse cuts', mode, c.visits, 'starting weighted', ids[0], flush=True)
    stats = c.tabulate()
    stats.update(index_sha256=hashlib.sha256(np.asarray(ids, dtype='<u4').tobytes()).hexdigest(),
                 first_row=ids[0], last_row=ids[-1], mixed_sha256=digest(mix),
                 moments_sha256=digest(sample), batched_matches_literal=True)
    costs = {}
    for key, result in stats['paths'].items():
        costs[key] = {tag:result.pop(tag) for tag in tuple(result) if '_spare' in tag}
    print('PROJECTED', {k:(v["rank_T_spare37"][-1],v["word_T_spare37"][-1]) for k,v in costs.items()}, flush=True)
    return stats, costs


def main():
    ref = json.loads((R13/'odd.json').read_text('utf-8'))['VERIFIED']['cohorts']
    data = j.data6()
    assert not data.flags.writeable
    # Probe the exact touching boundary with all tail lengths before full replay.
    for n in range(1, 36):
        selected = data[j.COHORTS['weighted']][-16:, :70].T.astype(Z).reshape(N, 2, -1)[:n].copy()
        assert selected[0].any(0).all()
        control = scalar(selected.shape[-1])
        direct = selected.copy()
        grouped = selected.copy()
        transform(direct, control)
        transform(grouped, control, literal='packed')
        equal(direct, grouped)
        transform(grouped, control, True, literal='packed')
        equal(grouped, selected)
    print('VERIFIED all 35 short scalar lengths', flush=True)
    mixed_hash = hashlib.sha256()
    results = {}
    for name in ('historical', 'directed', 'missed_draws', 'synthetic', 'weighted'):
        source = (synthetic().T if name == 'synthetic' else
                  missed().T if name == 'missed_draws' else data[j.COHORTS[name]])
        results[name], regular = cohort(name, source, ref[name], name in ('historical', 'missed_draws'),
                                        mixed_hash if name in ('historical', 'directed', 'weighted') else None)
    ports = {}
    for key, rows, sha in [('mixed', sum(x['r13_mixed_rows'] for x in results.values()), mixed_hash.hexdigest()),
                           ('mixed_dense', results['weighted']['rows'], results['weighted']['sha256']['mixed'])]:
        check = json.loads((R13/(key+'.json')).read_text('utf-8'))['VERIFIED']['physical']
        assert (check['rows'], check['input_sha']) == (rows, sha), (rows, sha)
        ports[key] = dict(rows=rows, input_sha256=sha, exact_r13_input_match=True)
    print('VERIFIED both R13 mixed ports', ports, flush=True)
    assert len(regular) == 2818
    selected = regular[:1856]
    sample = data[j.COHORTS['weighted']][selected, :70].T.astype(Z)
    ranks, bounds = witness(sample, selected)
    grouped, band_cost = witness(sample, selected, "packed")
    assert ranks['mixed_sha256'] == grouped['mixed_sha256']
    assert bounds['groups'] == band_cost.pop('groups')
    bounds.update(band_cost)
    ledger = regular_ledger()
    band_report = grouped_ledger()
    a = sum(max(0, 2*(N-i)-3) for i in range(0,N,4))-4
    assert a == bounds['groups']['word_T_spare37'][0]//42
    assert (a+band_report['per_direction']['optimistic_payload_words'])*42 == bounds['touch_bands']['word_T_spare37'][0]
    for x in (sample[:, :8], missed()):
        v, stop, counts, hist = forward(x, "packed")
        equal(v, forward(x)[0])
        r, m, c, h = backward(v, "packed")
        equal(x, r)
        equal(stop, m)
        assert counts == c and hist == h
    verified = dict(license='Apache-2.0', benchmark='fixed public Google VQCC DQI, 35, bounded distance only',
                    scope='reversible word prototype and observed binary ranks, no gate simulation',
                    cohorts=results, reference_rows=103078, other_rows=654, comparisons_passed=True,
                    data_input='70 moments only', output='S0 S1 in t then positions 2..34 of R13 q tape',
                    reference='free_width_arch_13/receipts/odd.json', public_rank=70, r13_ports=ports,
                    degree_supplied_on_return=False, normalization_of_full_V=False,
                    long_inverse_register=False, full_denominator_register=False,
                    literal_factor_ledger=ledger, rank=ranks, grouped_factor_ledger=band_report,
                    grouped_rank=grouped, grouped_missed_draws=6,
                    local_scalar_checks=dict(lengths=list(range(1, 36)), lanes_per_length=16))
    projected = dict(build=False, new_score=None, net_saving=None, exact_T=None, exact_Q=None,
                     target_achieved=False, remaining_strict_targets_T=[73593, 89964],
                     baseline_R13_T=237463, ceiling_Q=877, data_bits=840, extra_bits_granted=37,
                     interpretation='The touch_bands and retain_prefix paths hide intermediate states. Only detailed includes all listed grouped updates. These are lower bounds at specified cuts, not gate prices or a score.',
                     price_columns=['forward', 'reverse', 'sum'], lower_bounds_T=bounds,
                     rank_model='One new independent Boolean function per CCX, affine gates free. Deterministic values, no extra input-dependent classical storage. At every selected cut all unoccupied wires can carry arbitrary nonlinear functions.',
                     word_model='Conditional R12 estimate allowing at most twelve new functions per operation priced at least 42 T.',
                     not_included=['coherent branches, stopping and routing', 'live synthesis and cleanup of short matrix controls',
                                   'physical gates, HMR signs and scratch', 'R13 terminal exceptions', 'contest qualification'])
    handoff = dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
                   exact_T=None, exact_Q=None, target_achieved=False,
                   technique='Direct Frobenius numerator and descending Euler factors with one overlap at twice the lowest index',
                   interface=verified['output'], input=verified['data_input'],
                   samples={k:v['rows'] for k,v in results.items()},
                   q_tape_hash_matches_R13=True, mixed_ports=ports, weighted=results['weighted'],
                   rank_witness=len(selected), reverse_cuts=ranks['reverse_matches'],
                   literal_factor_ledger=ledger['per_direction'], grouped_ledger=band_report['per_direction'],
                   grouped_reverse_cuts=grouped['reverse_matches'], projected=projected,
                   runner=r'python -I -B ..\guard.py check.py')
    for file, payload in [('receipt.json', dict(VERIFIED=verified, PROJECTED=projected)),
                          ('handoff.json', handoff)]:
        Path(file).write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
