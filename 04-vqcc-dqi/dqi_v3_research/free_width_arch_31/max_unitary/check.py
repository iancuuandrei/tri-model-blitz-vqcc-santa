# SPDX-License-Identifier: Apache-2.0
r"""Fixed public Google Quantum VQCC DQI [4095,4025,71], word experiment.
Run only with python -I -B ..\guard.py check.py from the assigned folder.
No old imports. The input driver and observer are outside the map.
See REPORT.md for provenance, quantifiers and circuit boundaries.
"""
from pathlib import Path
from collections import Counter
from functools import cache
from hashlib import sha256
import json
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
N, K, Z = 35, 2048, np.uint16
CUT = 23
LPORT = N-CUT-2
WIDTH = 2*LPORT
assert WIDTH == 20


def root(r):
    return LAB / ('free_width_arch_%02d' % r)


def rec(r, key):
    return json.loads((root(r)/'receipts'/(key+'.json')).read_text(encoding='utf-8-sig'))['VERIFIED']


def eq(a, b):
    if not np.array_equal(a, b):
        raise AssertionError((a.shape, b.shape, np.argwhere(a != b)[:4].tolist()))


def zeros(*shape):
    return np.zeros(shape, dtype=Z)


def wire(a):
    return np.ascontiguousarray(a.reshape(-1, a.shape[-1]).T, dtype='<u2').tobytes()


def bits(x):
    while x:
        v = x & -x
        yield v.bit_length()-1
        x ^= v


# Base field and q-adic coordinates. Polynomial 0x1053 from source76,
# R13 / R29 max_frontier, max_sparse. No tables read from prior programs.
def pm(a, b, polynomial=0x1053):
    s = 0
    while b:
        if b & 1:
            s ^= a
        b >>= 1
        a <<= 1
        if a >= 1 << (polynomial.bit_length()-1):
            a ^= polynomial
    return s


def power(a, n):
    s = 1
    while n:
        if n & 1:
            s = pm(s, a)
        a = pm(a, a)
        n >>= 1
    return s


def tables():
    g = next(i for i in range(2, 4096) if all(power(i, 4095//k) != 1 for k in (3, 5, 7, 13)))
    ex = zeros(16384)
    log = np.full(4096, 8191, Z)
    v = 1
    for i in range(4095):
        assert log[v] == 8191
        ex[i], log[v], v = v, i, pm(g, v)
    assert v == 1
    ex[4095:8190] = ex[:4095]
    inv = ex[4095-log.clip(0, 4095)]
    inv[0] = 0
    return ex, log, inv


EXP, LOG, INV = tables()


def mul(a, b):
    return EXP[LOG[a] + LOG[b]]


VEC = np.arange(4096, dtype=Z)
SQ, KAP = mul(VEC, VEC), mul(K, VEC)
SQRT = np.argsort(SQ).astype(Z)
assert SQRT[K] == 2464 and (mul(VEC, INV)[1:] == 1).all()


def lin(a, x):
    y = zeros(len(a), x.shape[1])
    for i, row in enumerate(a):
        use = np.flatnonzero(row)
        if len(use):
            y[i] = np.bitwise_xor.reduce(mul(row[use, None], x[use]), axis=0)
    return y


def eliminate(a, inverse=False):
    a = a.copy()
    rows, cols = a.shape
    if inverse:
        assert rows == cols
        a = np.column_stack((a, np.eye(rows, dtype=Z)))
    piv = 0
    for j in range(cols):
        choices = np.flatnonzero(a[piv:, j])
        if not len(choices):
            continue
        k = piv + int(choices[0])
        a[[piv, k]] = a[[k, piv]]
        a[piv] = mul(a[piv], INV[a[piv, j]])
        v = a[:, j].copy()
        v[piv] = 0
        a ^= mul(v[:, None], a[piv])
        piv += 1
        if piv == rows:
            break
    if inverse:
        eq(a[:, :cols], np.eye(cols, dtype=Z))
        return a[:, cols:]
    return piv


def quadratic(x, c=K):
    z = zeros(len(x)+2)
    z[2:] ^= x
    z[1:-1] ^= x
    z[:-2] ^= mul(x, c)
    return z


@cache
def chart(n):
    # Columns 1, X, q, Xq, ... truncated to n ordinary coefficients.
    a = zeros(n, n)
    v = np.ones(1, Z)
    for k in range(0, n, 2):
        a[:k+1, k] = v
        if k+1 < n:
            a[1:k+2, k+1] = v
        v = quadratic(v)
    return a


@cache
def unchart(n):
    return eliminate(chart(n), True)


def moment_maps():
    p = chart(71)[:, -1]
    h = zeros(70, 70)
    for i in range(70):
        h[i, :70-i] = p[i+1:]
    a = lin(unchart(70), h)
    return a, eliminate(a, True)


OPEN, CLOSE = moment_maps()


def chunks(v):
    for k in np.unique(v):
        yield int(k), np.flatnonzero(v == k)


def flat(a):
    return a.reshape(len(a)*2, a.shape[-1])


def grid(x):
    if len(x) & 1:
        x = np.vstack((x, zeros(1, x.shape[-1])))
    return x.reshape(len(x)//2, 2, x.shape[-1])


def order(a):
    if not len(a):
        return np.zeros(a.shape[-1], dtype=np.int16)
    nz = a.any(axis=1)
    return np.where(nz.any(axis=0), nz.argmax(axis=0), len(a))


def inv0(x):
    a, b = x
    norm = SQ[a] ^ mul(a, b) ^ KAP[SQ[b]]
    assert norm.all()
    return mul(np.stack((a ^ b, b)), INV[norm])


def times(x, y):
    a, b = x
    c, d = y
    ac = mul(a, c)
    return np.stack((ac ^ KAP[mul(b, d)], ac ^ mul(a ^ b, c ^ d)))


def addscaled(z, x, d):
    # Accumulate (a + b X)x in the q chart. X^2 = K + X + q.
    k = min(len(z), len(x))
    if not k:
        return
    a, b = d
    u, v = x[:k, 0], x[:k, 1]
    ac, bd = mul(a, u), mul(b, v)
    z[:k, 0] ^= ac ^ KAP[bd]
    z[:k, 1] ^= ac ^ mul(a ^ b, u ^ v)
    r = min(k, len(z)-1)
    z[1:r+1, 0] ^= bd[:r]


def prod(a, b, n):
    if len(a) > len(b):
        a, b = b, a
    z = zeros(n, 2, max(a.shape[-1], b.shape[-1]))
    for j, t in enumerate(a[:n]):
        addscaled(z[j:], b, t)
    return z


def div(x, f):
    # Coefficient order specifies a triangular quotient, never a lookup.
    x = x.copy()
    if not len(x):
        return x
    c = inv0(f[0])
    for j in range(len(x)):
        y = times(c, x[j])
        x[j] = y
        if j+1 < len(x):
            x[j+1, 0] ^= mul(y[1], f[0, 1])
            addscaled(x[j+1:], f[1:], y)
    return x


def unit(n, m):
    z = zeros(n, 2, m)
    z[0, 0] = 1
    return z


# A frame has i+1, i actual K words, even at a degree drop. NumPy's
# extra half-pair on an odd length is checked zero and never a data wire.
def exact(a, size):
    u = flat(a)
    assert not u[size:].any()
    return u[:size]


def push(f, g, d, e, k):
    # R13 frame propagation, degree after the step = k.
    r = e+1
    fn = prod(d, f, k//2+2)
    fn[r:r+len(g)] ^= g
    gn = zeros((k+1)//2, 2, f.shape[-1])
    gn[e:e+len(f)] = f
    return exact(fn, k+1), exact(gn, k)


def pop(fn, gn, e, i):
    # Read only the two new rows. Return degree i and an immediately
    # consumed pivot. The pivot itself is never part of another cut.
    f = gn[e:]
    r = e+1
    d = div(fn[:r], f)
    a = prod(f, d, len(fn)+1)
    a[:len(fn)] ^= fn
    assert not a[:r].any()
    return exact(f, i+1), exact(a[r:], i), d


# R24/R28 padding in squared coordinates. Its roots are disjoint from q.
def trace(a):
    t = 0
    for _ in range(12):
        t ^= a
        a = pm(a, a)
    assert t in (0, 1)
    return t


@cache
def places():
    sub = [v for v in range(4096) if power(v, 64) == v]
    t4 = [v for v in sub if power(v, 4) == v]
    t8 = [v for v in sub if power(v, 8) == v]
    y = next(v for v in sub if v not in t8)
    def coset(v):
        return min(v ^ w for w in sub)
    reserved = {coset(c) for c in (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502)}
    seeds = sorted({coset(c) for c in range(4096) if trace(c)} - reserved)
    groups = ([0], [0, 1], t4, t8, t8+[x ^ y for x in t8])
    out = tuple(tuple(a ^ b for b in t) for a, t in zip(seeds, groups))
    u = {v for row in out for v in row}
    assert len(u) == 31 and 2464 not in u and all(trace(v) for v in u)
    return out


@cache
def padding(h):
    x = np.array([0, 1] if h & 1 else [1], dtype=Z)
    for j, group in enumerate(places(), 1):
        if (h >> j) & 1:
            for c in group:
                x = quadratic(x, int(SQ[c]))
    assert len(x) == h+1 and x[h] == 1
    result = lin(unchart(h+1), x[:, None])
    assert result[:2].any()
    return result


def turn(F, G, pos=None):
    """Stream opposite columns without building the digit sequence.

    Forward: i is the active order on the left. Initially the right
    pair is H_(35-i),0. Backward: start at i=35 with the received
    padded pair, pop down to the zero second row, recognize the pad.
    The two degree declarations sum to 35 at each cut.
    """
    n = F.shape[-1]
    rev = pos is None
    if rev:
        pos = np.full(n, N, np.int16)
    else:
        pos = pos.copy()
    R, T = zeros(36, n), zeros(35, n)
    for i, ids in chunks(pos):
        R[:N-i+1, ids] = padding(N-i)
    result = np.full(n, -1, np.int16)
    for k in range(N, -1, -1):
        js = np.flatnonzero(pos == k)
        if not len(js):
            continue
        for e, sel in chunks(order(grid(G[:k, js]))):
            ix = js[sel]
            if e == (k+1)//2:
                assert rev or k == 0
                assert (F[:k+1, ix] == padding(k)).all()
                result[ix] = N-k
                pos[ix] = -1
                continue
            j = k-2*e-1
            assert j >= 0
            f, g, d = pop(grid(F[:k+1, ix]), grid(G[:k, ix]), e, j)
            # Replace both rows only after reading the two older controls.
            a, b = push(grid(R[:N-k+1, ix]), grid(T[:N-k, ix]), d, e, N-j)
            F[:j+1, ix] = f
            G[:j, ix] = g
            R[:N-j+1, ix] = a
            T[:N-j, ix] = b
            pos[ix] = j
    assert (pos == -1).all() and (result >= 0).all()
    if not rev:
        assert (result == N).all()
    return R, T, result


def forward(raw, observe):
    n = raw.shape[1]
    H = grid(lin(OPEN, SQ[raw[::-1]]))
    U = H.copy()
    F, G = zeros(36, n), zeros(35, n)
    F[0] = 1
    pos = np.zeros(n, np.int16)
    # Observer fields are not consumed by the forward map.
    observe.opening(H)
    for i in range(N):
        js = np.flatnonzero(pos == i)
        if not len(js):
            continue
        L = N-i
        for e, sel in chunks(order(U[:L, :, js])):
            if e == L:
                continue
            ix = js[sel]
            h, r = 2*e+1, e+1
            assert h <= L
            f = grid(F[:i+1, ix])
            g = grid(G[:i, ix])
            w = U[e:L, :, ix]
            assert w[0].any(0).all()
            d = div(unit(r, len(ix)), prod(f, w, r))
            fn, gn = push(f, g, d, e, i+h)
            # The compressed conjugate plane. F U_new = (1 + F_new W)/q^r.
            num = prod(grid(fn), w, L-e)
            num[0, 0] ^= 1
            assert not num[:r].any()
            un = div(num[r:], f)
            observe.pivot(i, e, ix, f, g, d, grid(fn), w, un)
            U[:L-h, :, ix] = un
            F[:i+h+1, ix], G[:i+h, ix] = fn, gn
            pos[ix] = i+h
    assert not U.any() or all(not U[:N-k, :, ix].any() for k, ix in chunks(pos))
    D, A, _ = turn(F, G, pos)
    assert D[35].all()
    # Independent Padé check using H only in this test, after the whole map.
    z = prod(grid(D), H, N)
    eq(exact(z, 35), A)
    pair = SQRT[np.vstack((lin(chart(36), D), lin(chart(35), A)))]
    observe.finish(pos)
    return pair


def backward(pair):
    # No observer, original moments, block length, weight or tape here.
    D = lin(unchart(36), SQ[pair[:36]])
    A = lin(unchart(35), SQ[pair[36:]])
    F, G, pos = turn(D, A)
    n = F.shape[-1]
    U = zeros(N, 2, n)
    for k in range(N, 0, -1):
        js = np.flatnonzero(pos == k)
        if not len(js):
            continue
        for e, sel in chunks(order(grid(G[:k, js]))):
            ix = js[sel]
            i, r = k-2*e-1, e+1
            assert i >= 0
            fn = grid(F[:k+1, ix])
            f, g, d = pop(fn, grid(G[:k, ix]), e, i)
            # W = (1 + q^r F U_new)/F_new, U=q^e W.
            a = unit(r+N-k, len(ix))
            a[r:] = prod(grid(f), U[:N-k, :, ix], N-k)
            w = div(a, fn)
            assert w[0].any(0).all()
            U[:e, :, ix] = 0
            U[e:N-i, :, ix] = w
            F[:i+1, ix], G[:i, ix] = f, g
            pos[ix] = i
    assert (pos == 0).all() and (F[0] == 1).all()
    return SQRT[lin(CLOSE, flat(U))][::-1]


# Independent input driver. R28 reorder.py, final_pair.py and R29 last.py
# specify the order. The 648 odd blocks are R13 odd.py with the R29
# max_frontier orientation. Only the resulting raw moments reach forward().
def moments(x, e):
    out = []
    for _ in range(70):
        e = mul(x, e)
        out.append(np.bitwise_xor.reduce(e, axis=0))
    return np.stack(out)


def challenge():
    rows = (rec(28, 'fresh')['cases'] + rec(28, 'singular')['construction']
            + rec(28, 'order_samples')['cohorts']['blind']['examples']
            + rec(28, 'fixed_order')['cohorts']['locked']['examples'])
    out = []
    for a in rows:
        pts = a['roots'] if 'roots' in a else a['original_points']
        e = a['amplitudes'] if 'amplitudes' in a else list(range(1, len(pts)+1))
        assert len(pts) == len(set(pts)) and min(pts) and min(e)
        raw = moments(np.array(pts, Z)[:, None], np.array(e, Z)[:, None])
        if 'raw' in a:
            eq(raw[:, 0], np.array(a['raw'], Z))
        out.append(raw)
    assert len(out) == 13
    return np.hstack(out).T


def forced():
    out = []
    for m in range(1, N+1):
        x = np.arange(1, m+1, dtype=Z)[:, None]
        diff = x ^ x.T
        np.fill_diagonal(diff, 1)
        slope = np.ones_like(x)
        for col in diff.T:
            slope = mul(slope, col[:, None])
        q = SQ[x] ^ x ^ K
        p = [np.ones_like(x)]
        for _ in range(N):
            p.append(mul(q, p[-1]))
        den = np.hstack([p[j] for e in range((m+1)//2) for j in (35-e, 36-m+e)])
        out.append(moments(x, INV[mul(mul(slope, x), den)]))
    x = np.hstack(out)
    assert sha256(wire(x)).hexdigest() == rec(13, 'odd')['cohorts']['synthetic']['hashes']['raw']
    return SQRT[x[::-1]].T


def norm_one_cases():
    # H(theta) = a + b theta. Construct the entire exceptional affine line
    # b=0 on the two nonzero locations 1,2. For h=0 use the empty support.
    # Mass at z in the squared/reversed series is m_z = e^2 x^140,
    # x=1/sqrt(z), so e = sqrt(m_z) z^35.
    z = np.array([1, 2], dtype=Z)[:, None]
    q = SQ[z] ^ z ^ K
    common = mul(VEC[None, :], INV[3])
    mass = mul(common, INV[np.array([power(int(w), 34) for w in q[:, 0]], Z)[:, None]])
    pts = INV[SQRT[z]]
    coeff = mul(SQRT[mass], np.array([power(int(w), 35) for w in z[:, 0]], Z)[:, None])
    raw = moments(pts, coeff)
    h = lin(OPEN[:2], SQ[raw[::-1]])
    eq(h[0], VEC)
    assert not h[1].any()
    return raw.T



def lift_probe(f, g, d, fn, w, un, e):
    """Literal coefficient-conjugate plane in the truncated ring, one lane.
    theta is conjugated and the indeterminate X is fixed. rho=(X+theta)^r.
    Checks the whole precision including q-adic carries, even when rho is
    a zero divisor. There is deliberately no inversion of rho in the ring.
    """
    r, n = e+1, len(w)
    def extend(a, skip=0):
        out = zeros(n, 2, 1)
        if skip < n:
            out[skip:skip+min(len(a), n-skip)] = a[:n-skip, :, :1]
        return out
    def times_ring(a, b):
        return prod(a, b, n)
    def bar(a):
        return (a[0] ^ a[1], a[1])
    def mult(a, b):
        z = times_ring(a[0], b[0])
        return (z ^ KAP[times_ring(a[1], b[1])],
                z ^ times_ring(a[0] ^ a[1], b[0] ^ b[1]))
    def add_scaled(c, a, b):
        return (c ^ times_ring(a[0], b), times_ring(a[1], b))
    def same(a, b):
        eq(a[0], b[0])
        eq(a[1], b[1])
    def wedge(a, b):
        return times_ring(a[0], b[1]) ^ times_ring(a[1], b[0])
    f, g, d, fn, w, un = map(extend, (f, g, d, fn, w, un))
    one = unit(n, 1)
    x = zeros(n, 2, 1)
    x[0, 1] = 1
    rho = (one, np.zeros_like(one))
    for _ in range(r):
        rho = mult(rho, (x, one))
    tau = rho[1]
    eq(tau[0], one[0])
    same(mult(rho, bar(rho)), (extend(one, r), np.zeros_like(one)))
    v = div(one ^ extend(times_ring(g, w), r), f)
    eq(v ^ times_ring(d, w), extend(un, r))
    P = add_scaled(v, bar(rho), w)
    C = add_scaled(extend(g, r), bar(rho), f)
    Pn = add_scaled(w, bar(rho), un)
    Cn = add_scaled(extend(f, r), bar(rho), fn)
    eq(wedge(P, C), tau)
    eq(wedge(Pn, Cn), tau)
    t = div(d, tau)
    def shear(a):
        return (bar(a)[0] ^ times_ring(t, a[1]), a[1])
    same(shear(shear(P)), P)
    same(shear(P), mult(rho, Pn))
    same(mult(bar(rho), shear(C)), Cn)


class Observe:
    # Offline, write-only with respect to the map. This collects a reference
    # digest in R30's tape convention and an independent physical port fixture.
    def __init__(self, weighted, gates):
        self.hh = {k:sha256() for k in ('raw', 'tape_observer', 'padded', 'back')}
        self.hist, self.weights = Counter(), Counter()
        self.singular = self.inf = self.n = 0
        self.jumps = []
        self.literal = set()
        self.weighted = weighted
        self.ranks = {}
        self.gates = gates

    def opening(self, H):
        self.audit = np.zeros_like(H)
        self.singular += int((H[0, 1] == 0).sum())
        self.inf += int(((H[0, 0] == 1) & (H[0, 1] == 1)).sum())

    def pivot(self, i, e, ix, f, g, d, fn, w, un):
        self.hist[2*e+1] += len(ix)
        if e not in self.literal:
            lift_probe(f, g, d, fn, w, un, e)
            self.literal.add(e)
        self.audit[i+e:i+2*e+1, :, ix] = d
        if e and len(self.jumps) < 6:
            self.jumps.extend([[self.n+int(j), i, 2*e+1] for j in ix[:6-len(self.jumps)]])
        if e or not 1 <= i <= 32:
            return
        k = 33-i
        if self.weighted and i not in self.ranks and len(ix) >= 2*k+9:
            # Differences after removing d (or its inverse) and dividing by q.
            s = 2*k+9
            assert len(ix) >= s
            def factor(a):
                out = zeros(k, 2, s)
                out[:min(k, len(g))] = g[:k, :, :s]
                return flat(div(out, a))
            a = factor(f[:, :, :s])
            b = factor(prod(d[:, :, :s], fn[:, :, :s], k))
            def r(v):
                return eliminate(v[:, 1:] ^ v[:, :1])
            fw, bw = r(a), r(b)
            assert fw == bw == 2*k, (i, fw, bw)
            self.ranks[i] = [fw, bw, s]
        if i == CUT and self.gates is not None:
            # un = b + d Z + q (G/F) Z. Compute b independently of un.
            coeff = div(g[:k], f)
            assert len(coeff) == k
            x = w[1:1+k]
            b = prod(fn, w[:1], k+2)
            b[0, 0] ^= 1
            assert not b[0].any()
            initial = div(b[1:], f) ^ prod(w[1:], d, k+1)
            eq(initial[0], un[0])
            eq(initial[1:] ^ prod(coeff, x, k), un[1:])
            self.gates.add(flat(coeff), flat(x), flat(initial[1:]), flat(un[1:]), self.weighted)

    def finish(self, pos):
        for v, ids in chunks(pos):
            self.weights[v] += len(ids)
        self.hh['tape_observer'].update(wire(self.audit))
        del self.audit

    def batch(self, raw):
        raw = np.ascontiguousarray(raw.T)
        pair = forward(raw, self)
        back = backward(pair)
        eq(back, raw)
        for k, x in [('raw', raw), ('back', back), ('padded', pair)]:
            self.hh[k].update(wire(x))
        self.n += raw.shape[1]

    def report(self, name):
        h = {k:v.hexdigest() for k, v in self.hh.items()}
        assert h['raw'] == h['back']
        if name in ('weighted', 'challenge'):
            ref = rec(30, 'linked30')['physical' if self.weighted else 'challenge']
            assert h['raw'] == ref['raw_sha'], h
            assert h['padded'] == ref['padded_sha'], h
            assert h['tape_observer'] == ref['reference_tape_sha'], h
        if name == 'challenge':
            assert self.hist[3] == 2 and sorted(self.jumps) == [[0, 20, 3], [1, 5, 3]]
        if name == 'weighted':
            assert self.hist == {1:3178965} and len(self.ranks) == 32
        if name == 'forced':
            assert set(self.hist) == set(range(1, 36, 2))
            assert h['tape_observer'] == rec(13, 'odd')['cohorts']['synthetic']['hashes']['tape']
        if name == 'norm_one':
            assert self.singular == 4096 and self.weights == {0:1, 2:4095}
        print('VERIFIED', name, self.n, h['padded'], 'norm-one', self.singular, flush=True)
        a = dict(rows=self.n, sha256=h, blocks=dict(self.hist), weights=dict(self.weights),
                 constant_shift_norm_one=self.singular, constant_shift_infinite=self.inf,
                 literal_lift_lengths=sorted(2*j+1 for j in self.literal),
                 first_jumps_row_index_length=self.jumps, failed_pade=0, failed_raw_return=0)
        if self.ranks:
            a['ranks_forward_reverse_sample_count'] = self.ranks
        return a


def cohort(name, rows, gates=None):
    obs = Observe(name == 'weighted', gates)
    for start in range(0, len(rows), 4096):
        obs.batch(rows[start:start+4096, :70])
        if obs.n % 20480 == 0:
            print('weighted rows', obs.n, flush=True)
    return obs.report(name)


# 42-product symmetric multiplication over K. The GF4/GF16 places and
# interpolation are adapted from R29 max_sparse/check.py, Apache-2.0.
# Reconstruct the binary output factors from all 144 basis products here.
def xor_values(it):
    v = 0
    for t in it:
        v ^= t
    return v


def solve_binary(columns):
    piv = {}
    for j, v in enumerate(columns):
        w = 1 << j
        while v:
            k = v.bit_length()-1
            if k not in piv:
                piv[k] = v, w
                break
            a, b = piv[k]
            v, w = v ^ a, w ^ b
        assert v

    def solve(v):
        w = 0
        while v:
            a, b = piv[v.bit_length()-1]
            v, w = v ^ a, w ^ b
        return w
    return solve


@cache
def factors():
    omega = next(v for v in range(2, 4096) if pm(v, v) ^ v == 1)
    basis = solve_binary([pm(power(2, k), z) for k in range(6) for z in (1, omega)])
    to4 = solve_binary([1, 6, 2, pm(2, 6, 19)])

    def evalpoly(v, x, n):
        if x is None:
            return v >> 10
        a = 0
        for j in range(10, -1, -2):
            c = (v >> j) & 3
            if n == 4:
                c = (c & 1) ^ (6 if c & 2 else 0)
            a = pm(a, x, 7 if n == 2 else 19) ^ c
        return a if n == 2 else to4(a)

    forms = []
    for n, xs in ((2, (0, 1, 2, 3, None)), (4, (2, 4, 8))):
        for x in xs:
            cols = [evalpoly(basis(1 << j), x, n) for j in range(12)]
            masks = [1, 2, 3] if n == 2 else [i*j for i in (1, 2, 3) for j in (1, 4, 5)]
            for m in masks:
                forms.append(sum(((v & m).bit_count() & 1) << j for j, v in enumerate(cols)))
    assert len(forms) == 42
    p = {}
    rows = [sum(((v >> j) & 1) << k for k, v in enumerate(forms)) for j in range(12)]
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            x, y = a & b, pm(1 << i, 1 << j)
            while x:
                k = x.bit_length()-1
                if k not in p:
                    p[k] = x, y
                    break
                x, y = x ^ p[k][0], y ^ p[k][1]
            assert x or not y
    dest = []
    for j in range(len(forms)):
        x, y = p.get(j, (1 << j, 0))
        dest.append(y ^ xor_values(dest[t] for t in bits(x ^ (1 << j))))
    assert all(forms) and all(dest)
    for i, a in enumerate(rows):
        for j, b in enumerate(rows):
            assert xor_values(dest[k] for k in bits(a & b)) == pm(1 << i, 1 << j)
    return list(zip(forms, dest))


@cache
def network():
    # Multiply two independent elements of K[X]/q^10 into a third one.
    # Each record is a CCX conjugated by two parity stars and a fanout.
    m = WIDTH
    r = 2*m-1
    v = np.ones((r, r), dtype=Z)
    for j in range(1, r):
        v[:, j] = mul(v[:, j-1], VEC[:r])
    pre = lin(v[:, :m], chart(m))
    post = lin(unchart(r)[:m], eliminate(v, True))
    for j in range(m):
        a = grid(np.eye(m, dtype=Z)[:, j:j+1])
        eq(lin(post, mul(pre, pre[:, j:j+1])),
           flat(prod(a, grid(np.eye(m, dtype=Z)), m//2)))
    out = []
    for j in range(r):
        binary = mul(pre[j, :, None], 1 << np.arange(12, dtype=Z)).ravel()
        for u, t in factors():
            a = sum(((int(c) & u).bit_count() & 1) << k for k, c in enumerate(binary))
            b = sum(int(c) << (12*k) for k, c in enumerate(mul(post[:, j], t)))
            assert a and b and max(a, b).bit_length() <= 12*m
            out.append((tuple(bits(a)), tuple(bits(b))))
    return out


def packed(x):
    return [int.from_bytes(np.packbits((row >> j) & 1, bitorder='little'), 'little')
            for row in x for j in range(12)]


def ccx_stars(a, b, y, rev):
    # The registers are disjoint. Each control parity is computed on its
    # first bit and undone. A target star before and after the CCX fans
    # the product into the mask and cancels all previous target values.
    assert len(a) == len(b) == len(y) == 12*WIDTH
    net = network()
    t = cx = 0
    for sel, dest in (reversed(net) if rev else net):
        prod_bit = xor_values(a[j] for j in sel) & xor_values(b[j] for j in sel)
        for j in dest:
            y[j] ^= prod_bit
        t += 1
        cx += 4*(len(sel)-1) + 2*(len(dest)-1)
    return dict(CCX=t, CX=cx)


class Port:
    def __init__(self):
        self.items = []
        self.weights = 0
        self.n = 0

    def add(self, a, b, y, goal, weighted):
        assert a.shape == b.shape == y.shape == goal.shape and len(a) == WIDTH
        self.items.append(np.stack((a, b, y, goal)))
        self.n += a.shape[-1]
        if weighted:
            self.weights += a.shape[-1]

    def test(self, full=True):
        if full:
            assert self.weights >= 100000 and self.n > self.weights
        a, b, y, ref = np.concatenate(self.items, axis=-1)
        self.items = []
        ap, bp, yp = packed(a), packed(b), packed(y)
        orig = ap.copy(), bp.copy(), yp.copy()
        f = ccx_stars(ap, bp, yp, False)
        assert yp == packed(ref)
        # Apply single-qubit Z for each of the declared output planes.
        # The independent word calculation contains no measured controls.
        mask = [(41*j+17) % 4096 for j in range(WIDTH)]
        phase = xor_values(yp[12*j+k] for j, v in enumerate(mask) for k in bits(v))
        err = np.bitwise_xor.reduce(ref & np.array(mask, Z)[:, None], axis=0)
        par = np.array([int(t).bit_count() & 1 for t in range(4096)], np.uint8)[err]
        assert phase == int.from_bytes(np.packbits(par, bitorder='little'), 'little')
        assert 0 < phase.bit_count() < self.n
        r = ccx_stars(ap, bp, yp, True)
        assert f == r and (ap, bp, yp) == orig and f['CCX'] == 42*(2*WIDTH-1)
        print('VERIFIED isolated port', self.weights, self.n, f, flush=True)
        return dict(role='supplied beta=G/F, Z and initial target at simple i=23; accumulation mod q^10',
                    rows=self.n, weighted_rows=self.weights, other_rows=self.n-self.weights,
                    exact_scalar_rank=2*WIDTH-1, forward=f, reverse=r, forward_T=f['CCX'],
                    reverse_T=r['CCX'], total_T=2*f['CCX'], peak_Q=3*12*WIDTH, HMR=0,
                    scratch_Q=0, phase_probe_Z=sum(m.bit_count() for m in mask),
                    phase_ones=phase.bit_count(), binary_basis_products=144, polynomial_basis_products=WIDTH**2,
                    goal_sha256=sha256(wire(ref)).hexdigest(), phase_sha256=sha256(np.packbits(par, bitorder='little')).hexdigest(),
                    failed_value=0, failed_phase=0, failed_restoration=0,
                    excludes='formation of three operands, integration with the full data, R30 phase')


def barrier():
    # r=rank of the multiplier space after subtracting one fixed value.
    # Exact per-cut bound for the single, separated K-bilinear layer.
    # Indices start at zero. L counts q digits AFTER the step.
    rows = []
    for i in range(34):
        L = 34-i
        n = 2*L
        rank_f, rank_b = (n+1 if i == 0 else 2*n-1), 2*n-1
        normalized = max(0, 2*(n-2)-1) if i else 0
        rows.append((i, L, rank_f, rank_b, normalized))
    f, b, j = (sum(r[k] for r in rows) for k in (2, 3, 4))
    assert (f, b, j) == (2280, 2346, 2080)
    return dict(ranks_by_cut_i_L_forward_back_discounted_each=rows,
                scalar_products=dict(forward=f, backward=b, discounted_each_way=j),
                scope='one separated layer of scalar K products per simple cut, unrestricted q-adic tails')


def fixtures():
    data = np.load(root(6)/'tmp'/'tape.npy', mmap_mode='r', allow_pickle=False)
    assert data.shape == (103078, 141) and data.dtype == Z
    return data


def scan_interface():
    # R28 gains() as a scalar identity, not a phase-circuit execution.
    z = VEC[1:]
    quadratic_part = SQ[z] ^ z
    den = np.ones_like(z)
    for c in (3092, 4045, 4033, 3890, 2089, 3639, 3133, 2502):
        den = mul(den, SQ[quadratic_part ^ c])
    q = quadratic_part ^ int(SQRT[K])
    z70 = np.ones_like(z)
    for _ in range(35):
        den = mul(den, q)
        z70 = mul(z70, SQ[z])
    gain = mul(z70, INV[den])
    assert gain.all()
    eq(mul(gain, den), z70)
    return dict(points=len(gain), sha256=sha256(gain.astype('<u2')).hexdigest(),
                checked='gain M q_*^35 = z^70', R30_phase_executed=False)


def save(path, data):
    text = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    path.write_text(text, encoding='utf-8')
    assert path.read_text(encoding='utf-8') == text
    return sha256(path.read_bytes()).hexdigest()


def main():
    port = Port()
    data = fixtures()
    results = {}
    for name, a in [('challenge', challenge()), ('forced', forced()),
                    ('historical', data[102400:102414, :70]),
                    ('directed', data[102414:, :70]),
                    ('norm_one', norm_one_cases()), ('weighted', data[:102400, :70])]:
        results[name] = cohort(name, a, port)
    ranks = barrier()
    physical = port.test()
    verified = dict(cohorts=results, isolated_accumulator=physical, rank_theorem=ranks,
                    scan_gain=scan_interface(), algorithm='compressed conjugate shear with streaming column reversal',
                    frame_and_tail_K_words=71, turn_K_words=72, word_control_and_temporaries_included=False,
                    reference='R30/receipts/linked30.json weighted and challenge raw, observer and padded hashes',
                    fixture='R06/tmp/tape.npy mapped read-only, [:, :70] only',
                    check_py_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    f = ranks['scalar_products']
    cost = 42
    normal = 2*cost*f['discounted_each_way']
    full = cost*(f['forward'] + f['backward'])
    frame = cost*sum(i+2 for i in range(1, 35))
    assert (normal, full, frame) == (174720, 194292, 27846)
    projected = dict(build=False, net_saving=None, full_T=None, full_Q=None, score=None,
                     price_T_per_K_product=cost, budget_front_285B_at_880Q=171922,
                     tail_rank_tariff_full_T=full, tail_rank_tariff_discounted_T=normal,
                     excess_over_285B_budget_T=normal-171922,
                     separate_frame_once_T=frame, discounted_with_one_frame_T=normal+frame,
                     inherited_downstream_R30_T=137017, discounted_and_frame_and_downstream_T=normal+frame+137017,
                     exclusions='fixed one-layer K-bilinear tail model, no global gate lower bound. '
                                'No price for pivots, control, turn, scratch, HMR or integrated return.',
                     official_run=False, upload=False)
    sha = save(HERE/'receipt.json', dict(VERIFIED=verified, PROJECTED=projected))
    handoff = dict(build=False, net_saving=None, scope='public VQCC DQI [4095,4025,71] only',
                   verified='word forward/backward without a tape, fixed-shift barrier, disjoint-port accumulator only',
                   weighted_rows=results['weighted']['rows'], weighted_padded_sha256=results['weighted']['sha256']['padded'],
                   weighted_raw_sha256=results['weighted']['sha256']['raw'],
                   challenge_padded_sha256=results['challenge']['sha256']['padded'],
                   gate_rows=physical['rows'], gate_weighted_rows=physical['weighted_rows'],
                   isolated_T=physical['total_T'], isolated_Q=physical['peak_Q'],
                   single_layer_discounted_T=normal, full_T=None, full_Q=None,
                   open_items='multi-step or data-dependent tail coordinates, coherent memory and controls, HMR and global phase',
                   receipt_sha256=sha)
    print('receipt', sha, 'handoff', save(HERE/'handoff.json', handoff), flush=True)


if __name__ == '__main__':
    main()
