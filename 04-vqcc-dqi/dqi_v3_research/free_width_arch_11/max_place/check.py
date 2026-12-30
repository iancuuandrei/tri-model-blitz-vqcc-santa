# SPDX-License-Identifier: Apache-2.0
r"""A fixed quadratic place, a shared digit and a folded Sylvester congruence.
DQI only. From max_place with the supplied CPU prefix run
python -I -B ..\guard.py check.py
All ranks below count base-field multiplications on words only.
"""
from pathlib import Path
from collections import Counter
from functools import lru_cache as cached
import hashlib
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
R9 = LAB / 'free_width_arch_09'
R10 = LAB / 'free_width_arch_10'
sys.path.insert(0, str(R10 / 'chair'))
import no_projection as j

M, sq, inv, root = j.mul, j.sq, j.I, j.ref.sqrt_table
N = 17
I32 = np.int32


def trace(z):
    t = np.zeros_like(z)
    for _ in range(12):
        t ^= z
        z = sq(z)
    return t

# X^2+X+D. The absolute trace of D is one.
D = 2048


def zeros(n, w):
    return np.zeros((n, w), dtype=I32)


def eye(n):
    return np.eye(n, dtype=I32)


def eq(x, y):
    assert x.shape == y.shape and np.array_equal(x, y), (x.shape, y.shape, np.argwhere(x != y)[:4])


def mm(a, b):
    """Small matrix product over the base field; only public coefficients."""
    return np.bitwise_xor.reduce(M(a[:, :, None], b[None, :, :]), axis=1)


def mat_inv(a):
    s = np.hstack((a, eye(len(a))))
    for i in range(len(a)):
        k = i + int(np.flatnonzero(s[i:, i])[0])
        if i != k:
            s[[k, i]] = s[[i, k]]
        s[i] = M(s[i], inv[s[i, i]])
        h = s[:, i:i+1].copy()
        h[i] = 0
        s ^= M(s[i], h)
    eq(s[:, :len(a)], eye(len(a)))
    return s[:, len(a):]


def Qmul(x):
    z = zeros(len(x)+2, x.shape[1])
    z[2:] ^= x
    z[1:-1] ^= x
    z[:-2] ^= M(D, x)
    return z


def Qpower(x, k):
    for _ in range(k):
        x = Qmul(x)
    return x


def Qsplit(x):
    """[remainder (two words), quotient] for the public X^2+X+D."""
    a = x.copy()
    for i in reversed(range(2, len(a))):
        a[i-1] ^= a[i]
        a[i-2] ^= M(D, a[i])
    return a


def split_power(x, k):
    for _ in range(k-1):
        x = Qsplit(x)[2:]
    return Qsplit(x)[1]


def bridge():
    """Columns of U,V -> W U + (X W+1) V, W=Q^8."""
    w = Qpower(eye(N), 8)
    a = np.vstack((w, zeros(1, N)))
    b = np.vstack((zeros(1, N), w))
    b[:N] ^= eye(N)
    return np.hstack((a, b))


@cached(None)
def matrix(tag, n):
    if tag == 'pack':
        return bridge()
    if tag == 'top':
        a = eye(34)
        a[:-1, -1] = 0
        a[17:-1, -1] = Qpower(eye(1), 8)[:-1, 0]
        return a
    if tag == 'grid':
        # Coordinates in 1, X, Q, XQ, Q^2, ... . One map at each external cut.
        x = eye(n)
        for k in range(0, n-1, 2):
            x[k:] = Qsplit(x[k:])
        return x
    if tag == 'join':
        # (q_{m-2}, gamma_m) -> Q q_{m-2}+gamma_m
        return np.hstack((Qmul(eye(n-2)), eye(n)[:, :2]))
    if tag == 'trim':
        assert n
        return Qmul(eye(n))[2:]
    if isinstance(tag, tuple) and tag[0] == 'tap':
        # The two indicated forms plus v[2:] are a square linear map.
        p = tag[1]
        x = np.vstack((zeros(2*p-2, n), eye(n)))
        t = eye(n)
        t[0] = split_power(x, p)
        t[1] = split_power(np.vstack((zeros(1, n), x)), p)
        return t
    raise AssertionError(tag)


@cached(None)
def change(tag, n, up, ret):
    a = matrix(tag, n)
    if ret:
        a = mat_inv(a)
    return a.T if up != ret else a


def lin(a, x):
    """Public GF-linear map (binary linear in this benchmark)."""
    return np.bitwise_xor.reduce(M(a[:, :, None], x[None, :, :]), axis=1)


def const(tag, x, up, ret):
    return lin(change(tag, len(x), up, ret), x)


def reciprocal(c):
    a, b = c
    norm = sq(a) ^ M(a, b) ^ M(D, sq(b))
    assert np.all(norm)
    return M(np.vstack((a ^ b, b)), inv[norm])


def ext(c, z, tr=False):
    """Three products over GF(4096) for the quadratic digit (or its transpose)."""
    a, b = c
    u, v = z
    if tr:
        t = M(a ^ b, v)
        return np.vstack((M(a, u ^ v) ^ t, M(b, M(D, u)) ^ t))
    t = M(a, u)
    return np.vstack((t ^ M(D, M(b, v)), t ^ M(a ^ b, u ^ v)))


@cached(None)
def rank_plan(tag, n):
    """Fixed linear forms on the input grid; the two nonlinear updates share b."""
    src = eye(n)
    if tag == 'tail':
        # n = length(C)-1. Ignore the monomial constant of C since the quotient
        # of its product with either linear digit vanishes. Compose the public
        # input/output basis changes into the Vandermonde forms at setup only.
        src = change('grid', n+1, True, True)[1:, 1:]
        proj = Qsplit(np.vstack((zeros(1, n+1), eye(n+1))))[2:]
        out = mm(matrix('grid', n), proj)
    elif tag == 'high':
        out = eye(n+1)[1:]
    else:
        assert tag == 'full'
        out = eye(n+1)
    if n == 1 and tag != 'full':
        a, b, p = eye(2)[1:], eye(1), eye(1)
    else:
        v = np.array([j.powrow(i, n+1) for i in range(n+1)], dtype=I32)
        a, b, p = v[:, :2], mm(v[:, :n], src), mm(out, mat_inv(v))
    # Exact tensor equality for every coefficient.
    for i in range(2):
        eq(mm(p, M(a[:, i:i+1], b)), mm(out[:, i:i+n], src))
    return a, b, p


def tails(alpha, gamma, c, den, rhs, bad, tr, price):
    """One shared evaluation of the pivot, one product for both RHS together."""
    if len(c) == 1:
        return
    a, b, p = rank_plan('tail', len(c)-1)
    e = lin(b, c[1:])
    if not bad:
        den[:len(p)] ^= lin(p, M(lin(a, alpha), e))
        price['den_tail'] += len(a)
    if tr:
        gamma ^= lin(a.T, M(lin(p.T, rhs[:len(p)]), e))
    else:
        rhs[:len(p)] ^= lin(p, M(lin(a, gamma), e))
    price['rhs_tail'] += len(a)


def convolution(tag, x, y, z, tr, price, key):
    """z ^= proj(x*y); if transposing, update y instead."""
    a, b, p = rank_plan(tag, len(y))
    assert len(z) == len(p)
    price[key] += len(a)
    if tr:
        y ^= lin(b.T, M(lin(a, x), lin(p.T, z)))
    else:
        z ^= lin(p, M(lin(a, x), lin(b, y)))


def central(g, tape, up, ret, price, folded):
    """Build the public permutations for one trajectory of the word algorithm.
    r,v name the short and long polynomials in the current pair. The first
    half of a fold reconstructs them; the other half retains only high windows.
    """
    r, v = [], [0]
    ops, taps = [], []
    for m in range(2, 18):
        _, bad, flip = tape[m]
        z, x = (r, v) if flip else (v, r)
        if m < 10 or not folded:
            z = z + [2*m-3, 2*m-2]
            ops.append(('join', z, None, m))
            if not bad and x:
                assert len(z) >= len(x)+1
                ops.append(('full', z[:len(x)+1], x, m))
        else:
            assert len(x) >= 2
            if z:
                ops.append(('trim', z, None, m))
            if not bad:
                assert len(z) >= len(x)-1
                ops.append(('high', z[:len(x)-1], x[1:], m))
            ops.append((('tap', m-9), x, None, m))
            taps.extend(x[:2])
            x = x[2:]
        r, v = (z, x) if bad else (x, z)
        assert len(r) < len(v)
    if folded:
        taps.extend(v)
        assert not r and len(v) == 1 and sorted(taps) == list(range(17))
    else:
        taps = r + [33] + v
        assert len(r) == 16 and len(v) == 17 and sorted(taps) == list(range(34))
    if up:
        g[taps] = g[:len(taps)].copy()
    for tag, src, ctrl, m in (reversed(ops) if up else ops):
        if ctrl is None:
            g[src] = const(tag, g[src], up, ret)
        else:
            y, z = g[ctrl], g[src]
            convolution(tag, tape[m][0], y, z, up != ret, price, 'center_'+tag)
            g[ctrl], g[src] = y, z
    if not up:
        g[:len(taps)] = g[taps]


@cached(None)
def direct_cross(ret):
    # W = Bez(Q^8,1) padded by a row and column, plus w w^t, w=Q^8.
    w = Qpower(eye(1), 8)[:, 0]
    W = M(w[:, None], w[None, :])
    for i in range(16):
        W[i, :16-i] ^= w[1+i:]
    delta = eye(17)
    delta[:, 16] = w
    cross = mm(delta.T, mat_inv(W))
    # [0,K;K^t,0]^-1 has upper-right block K^-t.
    return mat_inv(cross).T if ret else cross


def turn(g, tape, ret, price):
    """Compare the full Sylvester coordinates with their high-window version."""
    baseline = Counter()
    z = g.copy()
    central(z, tape, False, ret, baseline, False)
    k = direct_cross(ret)
    z = np.vstack((lin(k, z[17:]), lin(k.T, z[:17])))
    central(z, tape, True, ret, baseline, False)
    central(g, tape, False, ret, price, True)
    g = np.vstack((g[17:], g[:17]))
    central(g, tape, True, ret, price, True)
    eq(g, z)
    return g, sum(baseline.values())


def qdigit(c):
    return c[:2] if len(c) >= 2 else np.vstack((c, np.zeros_like(c)))


class SplitBatch(Exception):
    """Parallel CPU lanes need different layouts at the exceptional pivot."""


TOP = Qpower(eye(N), 8)
TOP_TRANS = TOP.T


def homogeneous(a, b, payload, ret=False):
    """17 quadratic/scalar clocks plus the fold. Reverse starts at (Y_V,Y_U).
    No expected output, order, Euclidean gap or saved transcript is an input.
    """
    price = Counter()
    width = b.shape[1]
    tape = {}
    g = zeros(34, width)
    saved = np.zeros(width, dtype=I32)
    assert np.all(b[17])
    f = const('pack', payload, False, ret)
    f = const('top', f, False, ret)
    scale = inv[b[17]]
    tau = M(a[17], scale)
    c = a[:17] ^ M(tau, b[:17])
    price['top_den'] += 18
    price['inverse'] += 1
    if not ret:
        g[-1] = M(f[-1], scale)
        f = f[:-1] ^ lin(TOP, M(g[-1], b[:17]))
    else:
        g[-1] = M(f[-1], b[17]) ^ np.bitwise_xor.reduce(M(b[:17], lin(TOP_TRANS, f[:-1])), axis=0)
        f = f[:-1]
    price['top_rhs'] += 18
    # The only conversions of the complete denominator and data arrays.
    b = const('grid', b, False, False)
    c = const('grid', c, False, False)
    f = const('grid', f, False, ret)
    for m in range(17, 0, -1):
        # Before swapping, lengths u=deg_cap(c)<v=deg_cap(b) for the unknown
        # multipliers of b,c. At an exceptional pivot their roles are exchanged.
        assert len(c) < len(b) and len(c)+len(b) == 2*m+1 and len(f) == 2*m-1
        remzero = ~np.any(qdigit(c), axis=0)
        exceptional = remzero & c.any(axis=0)
        if exceptional.any() and not exceptional.all():
            raise SplitBatch(exceptional)
        bad = bool(exceptional.all())
        stop = remzero & ~exceptional
        if np.any(stop):
            # Promise checks only; these readbacks never feed the algorithm.
            assert not const('grid', b[:, stop], True, True)[:-1].any() and np.all(b[-1, stop])
            if not ret:
                assert not const('grid', f[:, stop], True, True)[:m].any()
        assert not saved[stop].any()
        saved[stop] ^= m
        c[0, stop] ^= 1
        if m == 1:
            g[0] = M(f[0], c[0] if ret else inv[c[0]])
            price['inverse'] += int(not ret)
            price['last'] += 1
            break
        if bad:
            b, c = c, b
        u, v = len(c)-1, len(b)-1
        assert v >= 2
        cc = qdigit(c)
        ic = reciprocal(cc)
        price['inverse'] += 1
        price['norm_reciprocal'] += 3
        alpha = ext(ic, b[:2])
        gamma = ext(cc if ret else ic, f[:2], ret)
        price['den_digit'] += 3
        price['rhs_digit'] += 3
        if bad:
            assert not alpha.any()
        tails(alpha, gamma, c, b[2:], f[2:], bad, ret, price)
        g[2*m-3:2*m-1] = gamma
        flip = u > v-2
        tape[m] = alpha, bad, flip
        b, c = (c, b[2:]) if flip else (b[2:], c)
        f = f[2:]

    g, unfolded = turn(g, tape, ret, price)
    observed = saved.copy()   # readback only, not supplied to the inverse
    history = tuple(m for m in tape if tape[m][1])
    f = M(g[:1], c[0] if ret else inv[c[0]])
    price['inverse'] += int(not ret)
    price['last'] += 1
    c[0, saved == 1] ^= 1
    saved[saved == 1] ^= 1
    for m in range(2, 18):
        alpha, bad, flip = tape.pop(m)
        c, r = (b, c) if flip else (c, b)
        gamma = g[2*m-3:2*m-1]
        cc = qdigit(c)
        tails(alpha, gamma, c, r, f, bad, not ret, price)
        d = ext(cc, alpha)
        if not ret:
            ic = reciprocal(cc)
            price['inverse'] += 1
            price['norm_reciprocal'] += 3
        t = ext(cc if ret else ic, gamma, not ret)
        price['den_digit'] += 3
        price['rhs_digit'] += 3
        b = np.vstack((d, r))
        f = np.vstack((t, f))
        if bad:
            b, c = c, b
        c[0, saved == m] ^= 1
        saved[saved == m] ^= m
    assert not tape and not np.any(saved)
    b = const('grid', b, True, True)
    c = const('grid', c, True, True)
    f = const('grid', f, True, ret)
    scale = inv[b[17]]
    price['inverse'] += 1
    a = np.vstack((c ^ M(b[:17], tau), M(b[17], tau)))
    price['top_den'] += 18
    if ret:
        f ^= lin(TOP, M(g[-1], b[:17]))
        h = M(g[-1], b[17])
    else:
        h = M(g[-1] ^ np.bitwise_xor.reduce(M(b[:17], lin(TOP_TRANS, f)), axis=0), scale)
    price['top_rhs'] += 18
    f = const('top', np.vstack((f, h)), True, ret)
    return a, b, const('pack', f, True, ret), observed, [(width, price, history, unfolded)]


def solve(a, b, payload, ret=False):
    """Group only if a batch contains both regular and exceptional clocks."""
    try:
        return homogeneous(a, b, payload, ret)
    except SplitBatch as exc:
        take, = exc.args
    out = [np.empty_like(x) for x in (a, b, payload, payload[0])]
    prices = []
    for select in (take, ~take):
        *group, recs = solve(a[:, select], b[:, select], payload[:, select], ret)
        for dest, source in zip(out, group):
            dest[..., select] = source
        prices.extend(recs)
    return *out, prices


def stress():
    # Entire probe sets, unrestricted multipliers in the common-factor range.
    d = np.array([1076,2043,3420,690,3376,1388,251,1],dtype=I32)
    elements = np.arange(4096, dtype=I32)
    val = np.zeros_like(elements)
    for di in d[::-1]:
        val = M(val, elements) ^ di
    roots = np.flatnonzero(val == 0).tolist()
    assert len(roots) == 7 and min(roots) > 0
    x = root[np.pad(d, (28, 0))]
    a = x[::2]; b = x[1::2]
    c = a[:17] ^ M(M(a[17], inv[b[17]]), b[:17])
    assert np.array_equal(c[14:], [D, 1, 1]) and not c[:14].any()
    cases = [(a,b,14)]
    # B=X^17, A=X^s Q^k. Achieve every legal multiplicity 1..8 at once.
    for k in range(1,9):
        for s in range(17-2*k):
            a = np.zeros(18,dtype=I32)
            a[s:s+2*k+1] = Qpower(eye(1),k)[:,0]
            cases.append((a, eye(18)[17], s))
    a, b, orders = (np.array(r, dtype=I32).T for r in zip(*cases))
    # Every active basis vector in both rows and one zero. Mixed CPU layouts.
    a = np.repeat(a, 35, axis=1)
    b = np.repeat(b, 35, axis=1)
    orders = np.repeat(orders,35)
    u, v = np.tile(np.hstack((eye(34), zeros(34, 1))), (1,len(cases))).reshape(2,17,-1)
    u[np.arange(17)[:,None]<orders] = 0
    v[np.arange(17)[:,None]<orders] = 0
    rhs = np.vstack((u,v))
    aa, bb, y, s, f = solve(a,b,rhs)
    eq(aa,a);eq(bb,b);eq(s,orders)
    uu,vv = j.apply_pair(a,b,y[17:],y[:17])
    eq(uu,u);eq(vv,v)
    ar, br, z, s2, r = solve(aa,bb,y,True)
    eq(ar,a);eq(br,b);eq(z,rhs);eq(s2,s)
    assert sum(o[0] for o in f)==len(orders)
    lengths = Counter()
    for count, _, hist, _ in f:
        lengths[len(hist)]+=count
    assert min(lengths)>=1 and max(lengths)==8
    return dict(locator_without_padding=d.tolist(), nonzero_roots=roots,
                padding_power=28, first_C_eq_X14_Q=True,
                artificial_polynomial_pairs=len(cases)-1,
                columns=len(orders), exceptional_pivots_by_count=dict(sorted(lengths.items())),
                failed=0)


def digest_word_array(z):
    return np.ascontiguousarray(z.T, dtype='<u2').tobytes()


def price_summary(c, direct_count):
    assert set(c) == {'top_den','top_rhs','den_tail','rhs_tail','den_digit','rhs_digit',
                      'norm_reciprocal','last','inverse','center_full','center_high'}
    m = sum(c.values())-c['inverse']
    middle = c['center_full']+c['center_high']
    return dict(ledger=dict(c), folded_M=m, I=c['inverse'], direct_M=m-middle+direct_count,
                folded_center_M=middle, direct_center_M=direct_count, center_delta_M=direct_count-middle)


def run_batch(d, p, k0, l0):
    # Both external frames executed in coefficient space. T is a through word.
    h = j.first(d)
    s = h//2
    x = root[d]
    a, b = x[::2], x[1::2]
    w = root[p]
    t = M(w[-1], inv[b[17]])
    u, v = w[:34:2] ^ M(b[:17], t), w[1:34:2]
    payload = np.vstack((u, v))
    aa, bb, y, stops, fcost = solve(a, b, payload)
    eq(aa, a); eq(bb, b); eq(stops, s)
    l = zeros(35, len(t))
    l[:34:2], l[1:34:2], l[-1] = y[:17], y[17:], t
    k = j.dw.apply(d, l)

    # Validation only. No canonical word or order enters the solve.
    eq(np.where(np.arange(35)[:, None] < 2*s, 0, l), l0)
    eq(j.dw.apply(d, l0), k0)
    for shift, ix in j.groups(h):
        eq(j.rem(k[:, ix] ^ k0[:, ix], d[shift:, ix]), zeros(35-shift, len(k[0, ix])))
    # Unpack only from (D*,K). reverse_raw independently applies S J S^t.
    pp, ll = j.reverse_raw(d, k)
    eq(pp, p); eq(ll, l)
    xd = root[d]
    ar, br, restored, recovered, rcost = solve(
        xd[::2], xd[1::2], np.vstack((ll[:34:2], ll[1:34:2])), True)
    eq(ar, a); eq(br, b); eq(restored, payload); eq(recovered, s)
    dd = zeros(36, len(t))
    dd[::2], dd[1::2] = sq(ar), sq(br)
    pr = zeros(35, len(t))
    pr[:34:2] = sq(restored[:17] ^ M(br[:17], ll[-1]))
    pr[1:34:2] = sq(restored[17:])
    pr[-1] = sq(M(br[17], ll[-1]))
    eq(dd, d); eq(pr, p)
    # The homogeneous path is checked on the actual fixtures, not presumed.
    ledgers = {}
    for direction, records in (('forward', fcost), ('return', rcost)):
        assert len(records) == 1
        size, terms, hist, dense = records[0]
        assert size == len(t) and hist == () and dense == 304
        ledgers[direction] = price_summary(terms, dense)
    readbacks = dict(reference_D_K=np.vstack((d,k0)), reference_L=l0, new_D_K=np.vstack((d,k)),
                     new_L=l, restored_D_P=np.vstack((dd,pr)), input_D_P=np.vstack((d,p)))
    return (s, int(np.any(l != l0, axis=0).sum()), int(np.any(k != k0, axis=0).sum()),
            ledgers, readbacks)


def actual():
    rows, p = j.dw.data()
    note = j.read(R9/'receipts'/'dual35.json')['VERIFIED']
    terminal = j.read(R9/'receipts'/'terminal35.json')['VERIFIED']
    file = R9/'tmp'/'dual35-u16.bin'
    assert j.digest(file) == note['fixture_sha256']
    h = np.memmap(file, dtype='<u2', mode='r', shape=(103078,35))
    prices, begin, report = None, 0, {}
    for key, n in [('historical',14), ('directed',664), ('weighted',102400)]:
        starts, noncanonical, changed, hashes = Counter(), 0, 0, {}
        for pos in range(begin, begin+n, 1536):
            sl = slice(pos, min(pos+1536, begin+n))
            s, c1, c2, charges, observations = run_batch(
                rows[sl,:36].T.astype(I32), p[sl].T.astype(I32),
                rows[sl,71:].T.astype(I32), h[sl].T.astype(I32))
            if prices is None:
                prices = charges
            assert prices == charges
            starts.update(map(int, s))
            noncanonical += c1
            changed += c2
            for tag, data in observations.items():
                hashes.setdefault(tag, hashlib.sha256()).update(digest_word_array(data))
        begin += n
        evidence = {k:v.hexdigest() for k,v in hashes.items()}
        assert evidence['reference_L'] == note['cohorts'][key]['hashes']['dual']
        assert evidence['reference_D_K'] == note['cohorts'][key]['hashes']['all_D_K']
        assert evidence['input_D_P'] == evidence['restored_D_P']
        report[key] = dict(rows=n, orders_s=dict(sorted(starts.items())),
                           noncanonical_L=noncanonical, changed_K=changed,
                           nonzero_C_divisible_by_Q=0, failed=0, hashes=evidence)
        print('VERIFIED', key, n, 'different L/K', noncanonical, changed, flush=True)
    assert begin == len(rows) == len(p) == len(h)
    pins = dict(rows=terminal['fixture_sha256'], P=terminal['P_sha256'], dual=note['fixture_sha256'])
    return report, prices, pins


def write(name, obj):
    (HERE/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    assert int(trace(np.array(D, dtype=I32))) == 1
    synthetic = stress()
    print('VERIFIED exceptional columns', synthetic['columns'], flush=True)
    cohorts, prices, pins = actual()
    total = {k:sum(z[k] for z in prices.values()) for k in ('folded_M','direct_M','I','center_delta_M')}
    assert total == dict(folded_M=2232, direct_M=2492, I=54, center_delta_M=260)
    verified = dict(
        scope='DQI dual port, word algorithm, shared quadratic remainder. No gates.',
        spdx='Apache-2.0', script_sha256=j.digest(HERE/'check.py'), input_sha256=pins,
        place_ascending=[D,1,1], absolute_trace=1, fixed_W='Q^8', packing='W U + (X W+1) V',
        implementation='One Q-adic grid throughout. Shared pivot evaluations for one joint RHS product and a separate denominator product. Both directions compare full and folded congruence.',
        cohorts=cohorts, exceptional_tests=synthetic,
        costs_on_actual_ports=dict(
            unit='M = product of two variable GF(4096) words. I = nonzero base-field inversion. Public linear maps, routing and bit tests excluded.',
            scope='A,B,U,V,T to A,B,Y_V,Y_U,T and inverse. T passes through. External frames excluded.',
            by_direction=prices, both=total),
        failed_values=0, failed_inverse=0, failed_folded_vs_direct=0,
        physical_phases_tested=False)
    missing = ['coherent tracking of singular and exceptional pivots and their changing register layouts',
               'in-place extension division, accounting for all ancillas and HMR signs',
               'tape source, integrated scan and qualification']
    projected = dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
                     missing=missing)
    handoff = dict(spdx='Apache-2.0', owner='max_place', build=False, net_saving=None,
                   status='VERIFIED_WORDS_ONLY', report='REPORT.md', program='check.py',
                   receipt='receipt.json', weighted=cohorts['weighted']['rows'],
                   directed=cohorts['directed']['rows'], historical=cohorts['historical']['rows'],
                   failed=0, exceptional_columns=synthetic['columns'],
                   shared_rhs_products_per_quadratic_place=1,
                   port='A,B,U,V,T <-> A,B,Y_V,Y_U,T with free kernel prefix',
                   place_ascending=[D,1,1], actual_both=total,
                   next_step='Price a reversible GF(4096^2) scale and the role changes on the available scratch wires.',
                   missing=missing)
    write('receipt.json', dict(VERIFIED=verified, PROJECTED=projected))
    write('handoff.json', handoff)
    print('VERIFIED word counts', total, flush=True)


if __name__ == '__main__':
    main()
