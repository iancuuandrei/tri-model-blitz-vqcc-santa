# SPDX-License-Identifier: Apache-2.0
"""Fixed Google VQCC DQI [4095,4025,71] only. Run in max_frontier through guard.py.

No legacy modules are executed. The only external data used are the archived
70-moment columns and local JSON receipts. See REPORT.md for derivations.
"""
from pathlib import Path
from collections import Counter
from functools import cache
import hashlib
import json
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
N, K, Z = 35, 2048, np.uint16


def receipt(r, name):
    f = LAB / ('free_width_arch_%02d' % r) / 'receipts' / (name + '.json')
    return json.loads(f.read_text(encoding='utf-8-sig'))['VERIFIED']


def equal(x, y):
    if not np.array_equal(x, y):
        raise AssertionError((x.shape, y.shape, np.argwhere(x != y)[:3].tolist()))


def canonical(a):
    return np.ascontiguousarray(a.reshape(-1, a.shape[-1]).T, dtype='<u2').tobytes()


# GF(4096) from source76/chart63.py. Construct a log table independently.
def tables():
    for g in range(2, 128):
        exp = np.zeros(16384, Z)
        logs = np.full(4096, 8191, Z)
        y = 1
        for i in range(4095):
            if logs[y] != 8191:
                break
            logs[y], exp[i] = i, y
            u, v, y = y, g, 0
            while v:
                if v & 1:
                    y ^= u
                v >>= 1
                u = (u << 1) ^ (0x1053 if u >= 2048 else 0)
        else:
            assert y == 1
            exp[4095:8190] = exp[:4095]
            inv = exp[4095 - logs.clip(0, 4095)]
            inv[0] = 0
            return logs, exp, inv
    raise AssertionError('no primitive element')


LOG, EXP, INV = tables()


def mul(x, y):
    return EXP[LOG[x] + LOG[y]]


ELTS = np.arange(4096, dtype=Z)
SQ = mul(ELTS, ELTS)
ROOT = np.argsort(SQ).astype(Z)
KAP = mul(K, ELTS)
assert (mul(ELTS, INV)[1:] == 1).all() and not (SQ ^ ELTS ^ K == 0).any()


def zero(*shape):
    return np.zeros(shape, Z)


def times(x, y):
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    ac = mul(a, c)
    return np.stack((ac ^ KAP[mul(b, d)], ac ^ mul(a ^ b, c ^ d)), -2)


def square(x):
    a, b = x[..., 0, :], x[..., 1, :]
    return np.stack((SQ[a] ^ KAP[SQ[b]], SQ[b]), -2)


def bar(x):
    y = x.copy()
    y[..., 0, :] ^= y[..., 1, :]
    return y


def recip(x):
    a, b = x
    return mul(bar(x), INV[SQ[a] ^ mul(a, b) ^ KAP[SQ[b]]])


def conv(x, y, n):
    z = zero(n, *x.shape[1:])
    for j in range(min(n, len(y))):
        r = min(len(x), n-j)
        z[j:j+r] ^= times(x[:r], y[j])
    return z


def xorprod(x, y):
    return np.bitwise_xor.reduce(times(x, y), axis=0)


def lin(m, x):
    y = zero(len(m), x.shape[1])
    for i, row in enumerate(m):
        ix = np.flatnonzero(row)
        y[i] = np.bitwise_xor.reduce(mul(row[ix, None], x[ix]), axis=0)
    return y


def invmat(m):
    n = len(m)
    a = np.column_stack((m, np.eye(n, dtype=Z)))
    for i in range(n):
        k = i + np.flatnonzero(a[i:, i])[0]
        a[[i, k]] = a[[k, i]]
        a[i] = mul(a[i], INV[a[i, i]])
        v = a[:, i].copy()
        v[i] = 0
        a ^= mul(v[:, None], a[i])
    equal(a[:, :n], np.eye(n, dtype=Z))
    return a[:, n:]


@cache
def bases():
    # R12/max_bridge basis('input',70), evaluated here by Horner:
    # X(t)=theta+t/(1+t), S=H(X(t))/(1+t).
    q = np.ones(1, Z)
    for _ in range(N):
        q = np.pad(q, (2, 0)) ^ np.pad(q, (1, 1)) ^ np.pad(KAP[q], (0, 2))
    h = zero(70, 70)
    for i in range(70):
        h[i, :70-i] = q[i+1:]
    v = zero(N, 2, 70)
    for row in h[::-1]:
        old = v
        v = np.stack((KAP[old[:, 1]], old[:, 0] ^ old[:, 1]), axis=1)
        v[0, 0] ^= row
        v[1:] ^= np.bitwise_xor.accumulate(old[:-1], axis=0)
    m = np.bitwise_xor.accumulate(v, axis=0).reshape(70, 70)
    return m, invmat(m)


def qblock(d, e):
    """Homogenized q^s multiples, exponent 2(e-s)+1. R14 chart formula."""
    ans = zero(2*e+2, *d.shape[1:])
    for s, w in enumerate(d):
        m = 2*(e-s)
        for k in range(0, m+1, 2):
            if k & m == k:
                ans[s+k] ^= w
                ans[s+k+1] ^= bar(w)
    return ans


def reference(jets):
    """R13/odd.py's separate P,W recurrence in the t basis. Test only."""
    a = jets.copy()
    b = np.zeros_like(a)
    out = np.zeros_like(a)
    cur = np.zeros(a.shape[-1], np.int16)
    hist = Counter()
    for i in range(N):
        ix = np.flatnonzero(cur == i)
        if not len(ix):
            continue
        L = N-i
        mask = a[:L, :, ix].any(axis=1)
        e0 = np.where(mask.any(0), mask.argmax(0), L)
        for e in np.unique(e0):
            e = int(e)
            if e == L:
                continue
            h = 2*e+1
            assert h <= L
            ids = ix[e0 == e]
            x = a[:L, :, ids]
            p = b[:L, :, ids].copy()
            d = recip(x[e])
            if not e:
                out[i][:, ids] = d
                w = p[:L-1].copy() ^ times(square(d), x[1:])
                if L > 1:
                    w[0] ^= bar(d)
                    w[1:] ^= times(square(bar(d)), x[:L-2])
            else:
                # Schoolbook inverse and triangular q digits, only in the oracle.
                v = zero(e+1, 2, len(ids))
                v[0] = d
                for j in range(1, e+1):
                    v[j] = times(d, xorprod(v[:j], x[e+1:e+1+j][::-1]))
                coeff = zero(e+1, 2, len(ids))
                for s in range(e+1):
                    coeff[s] = v[s] ^ qblock(coeff, e)[s]
                unit = qblock(coeff, e)
                equal(unit[:e+1], v)
                out[i+e:i+h, :, ids] = coeff
                z = zero(L, 2, len(ids))
                take = min(len(unit), L-e)
                z[e:e+take] ^= unit[:take]
                for j, u in enumerate(unit):
                    if 2*j >= L:
                        break
                    z[2*j:] ^= times(square(u), x[:L-2*j])
                assert not z[:h].any()
                w = z[h:] ^ p[:L-h]
            a[:L-h, :, ids], b[:L-h, :, ids] = w, x[:L-h]
            cur[ids] += h
            hist[h] += len(ids)
    return out, hist, cur


# Each digit has determinant t, even when a split interrupts an odd jump.
# State of the parser: m>=0 pending leading zeros, m<0 trailing words owed.
def apply_row(row, mode, d, reg):
    u, v = row
    # Open a block: (u,v) -> (L u+v,t u).
    # Continue: (u,v) -> (u+L v,t v). A leading zero has L=0.
    r = np.where(reg, u, v)
    w = np.where(reg, v, u)
    w ^= times(d, r)
    w[1:] ^= times(bar(d), r[:-1])
    # Additional dilation L=(d+bar(d)t)(1+t)^(2m).
    dilate = np.where(mode < 0, -mode-1, mode)
    for h in np.unique(dilate[(dilate != 0) & d.any(0)]):
        ids = np.flatnonzero((dilate == h) & d.any(0))
        m = int(h)*2
        for k in range(2, min(m+1, len(u)), 2):
            if k & m == k:
                w[k:, :, ids] ^= times(d[:, ids], r[:-k, :, ids])
                w[k+1:, :, ids] ^= times(bar(d[:, ids]), r[:-k-1, :, ids])
    row[0] = w
    v[1:] = r[:-1]
    v[0] = 0


def inverse_half(d, h):
    # z=1/d, hence z=d*z^2. Apart from slot zero this is strictly causal.
    z = np.empty_like(d[:h])
    z[0] = recip(d[0])
    assert z[0].any(0).all()
    for j in range(1, h):
        z[j] = xorprod(d[j::-2], square(z[:j//2+1]))
    return z


def projection(m, z, k):
    sq = square(z)
    return np.stack([xorprod(m[s::-2], sq[:s//2+1]) for s in range(k, len(m))])


def row0(n, b, pos):
    row = [zero(n, 2, b), zero(n, 2, b)]
    row[pos][0, 0] = 1
    return row


class Walk:
    """One triangular permutation. Scratch rows are not free gate inputs."""
    def __init__(self, x, back, probe=None, split=None):
        self.x = x.copy()
        self.b = x.shape[2]
        self.mode = np.zeros(self.b, np.int16)
        self.rows = [row0(len(x), self.b, 0)]
        self.back, self.probe, self.split = back, probe, split
        self.hit = np.zeros(self.b, bool)
        self.cross = Counter()
        self.visit(0, len(x))

    def leaf(self, i):
        f = self.rows[0][0][0]
        assert f.any(0).all()
        tail = self.mode < 0
        if not self.back:
            u = times(square(f), self.x[i])
            d = np.where(tail, u, recip(u))
            self.x[i] = d
        else:
            d = self.x[i].copy()
            self.x[i] = times(square(recip(f)), np.where(tail, d, recip(d)))
        reg = ~tail & d.any(0)
        self.hit |= (self.mode > 0) & reg
        for row in self.rows:
            apply_row(row, self.mode, d, reg)
        self.mode = np.where(reg, -self.mode, self.mode+1)

    def visit(self, i, n):
        if n == 1:
            self.leaf(i)
            return
        k = (n+1)//2 if self.split is None else self.split(i, n)
        j = i+k
        left = self.rows[0][0][:n].copy()
        self.rows.append(row0(n, self.b, 1))
        self.visit(i, k)
        c = self.rows.pop()[0]
        self.cross['partial_right_edge'] += int((self.mode < 0).sum())
        self.cross['zeros_at_edge'] += int((self.mode > 0).sum())
        right = self.rows[0][0][:n]
        # det(T_i)=t^i.  (phi_j+phi_i)/t^i = c/(left*right).
        den = right.copy() if i == 0 else conv(left, right, n)
        z = inverse_half(den, (n+1)//2)
        m = conv(c, den, n)
        delta = projection(m, z, k)
        if self.probe is not None:
            self.probe(i, n, k, den, c, m, z, self.x[j:i+n], delta)
        if not self.back:
            self.x[j:i+n] ^= delta
        self.visit(j, n-k)
        if self.back:
            self.x[j:i+n] ^= delta


def mixed(jets, probe=None):
    fwd = Walk(jets, False, probe)
    tape = fwd.x
    port = tape.copy()
    # Undo the small prefix, without keeping the first four jets as extra input.
    port[:4] = Walk(tape[:4], True).x
    return port, tape, fwd.hit, fwd.cross


def restore(port):
    # No tape, flags, saved matrices, lengths, or old frame enter here.
    t = port.copy()
    t[:4] = Walk(port[:4], False).x
    return Walk(t, True).x


def moments(x, e):
    w = mul(x, e)
    s = zero(70, w.shape[-1])
    for j in range(70):
        s[j] = np.bitwise_xor.reduce(w, 0)
        w = mul(x, w)
    return s


def synthetic():
    # R13/odd.py. Deliberately force initial or terminal odd jumps.
    out = []
    for m in range(1, N+1):
        x = np.arange(1, m+1, dtype=Z)[:, None]
        diff = x ^ x.T
        np.fill_diagonal(diff, 1)
        slope = np.ones_like(x)
        for col in diff.T:
            slope = mul(slope, col[:, None])
        q = SQ[x] ^ x ^ K
        powers = [np.ones_like(x)]
        for _ in range(N):
            powers.append(mul(powers[-1], q))
        powers = np.hstack([powers[k] for e in range((m+1)//2)
                            for k in (35-e, 36-m+e)])
        out.append(moments(x, INV[mul(mul(slope, x), powers)]))
    return np.hstack(out)


def fresh():
    return np.hstack([moments(np.array(row['roots'], Z)[:, None],
                              np.array(row['amplitudes'], Z)[:, None])
                      for row in receipt(28, 'fresh')['cases']])




# Transpose the two parity windows separately. No old gate code is imported.
def sm(a, b):
    return int(EXP[int(LOG[a])+int(LOG[b])])


def km(a, b):
    x, y = a & 4095, a >> 12
    u, v = b & 4095, b >> 12
    m = sm(x, u)
    return (m ^ sm(K, sm(y, v))) | ((m ^ sm(x ^ y, u ^ v)) << 12)


def bits(mask):
    while mask:
        lsb = mask & -mask
        yield lsb.bit_length()-1
        mask ^= lsb


def combine(columns, val):
    s = 0
    for bit in bits(val):
        s ^= columns[bit]
    return s


def power(x, n):
    t = 1
    for _ in range(n):
        yield t
        t = sm(t, x)


def vand_inv(points):
    v = np.array([list(power(int(x), len(points))) for x in points], Z)
    m = invmat(v)
    equal(lin(m, v), np.eye(len(points), dtype=Z))
    return m


@cache
def tensor():
    # R12/chair/digit.py: 6 coefficients in GF(16), 11 public points,
    # 2 layers of degree-two Karatsuba. Derive and check all binary terms.
    c = int(np.flatnonzero(SQ ^ ELTS == 1)[0])
    h = int(np.flatnonzero(SQ ^ ELTS == c)[0])
    base = [1, c, h, sm(c, h)]
    sub = [combine(base, k) for k in range(16)]
    reverse = {v: i for i, v in enumerate(sub)}
    theta = [1]
    for _ in range(10):
        theta.append(km(theta[-1], 4096))
    pivots = {}
    for i, v in enumerate([km(j, b) for j in theta[:6] for b in base]):
        tag = 1 << i
        while v:
            k = v.bit_length()-1
            if k not in pivots:
                pivots[k] = (v, tag)
                break
            v ^= pivots[k][0]
            tag ^= pivots[k][1]
    assert len(pivots) == 24

    def coords(v):
        t = 0
        while v:
            a, b = pivots[v.bit_length()-1]
            v ^= a
            t ^= b
        return t

    ans = []
    inv = vand_inv(sub[:11])
    for p, alpha in enumerate(sub[:11]):
        linear = [0]*4
        for bit in range(24):
            u, val = coords(1 << bit), 0
            for i, w in enumerate(power(alpha, 6)):
                val ^= sm(w, sub[(u >> (4*i)) & 15])
            for j in bits(reverse[val]):
                linear[j] |= 1 << bit
        val = 0
        for j in range(11):
            val ^= km(theta[j], int(inv[j, p]))
        for row, w in ((1, 1 ^ h), (2, c), (3, h)):
            for col, v in ((1, 1 ^ c), (2, 1), (3, c)):
                form = (col if row & 1 else 0) ^ ((col << 2) if row & 2 else 0)
                ans.append((combine(linear, form), km(val, sm(v, w))))
    assert len(ans) == 99 and all(a and b for a, b in ans)
    for i in range(24):
        for j in range(24):
            out = 0
            for a, b in ans:
                if (a >> i) & (a >> j) & 1:
                    out ^= b
            assert out == km(1 << i, 1 << j)
    return ans


def windows(n, k):
    for parity in (0, 1):
        ids = list(range(k + ((k ^ parity) & 1), n, 2))
        if ids:
            yield parity, ids, ids[-1]//2 + 1


@cache
def transpose(n, k):
    """Triples on M, z and target (in E). Middle product with implicit zeros."""
    terms = []
    for p, ids, u in windows(n, k):
        d = len(ids)
        r = u+d-1
        w = vand_inv(list(range(r)))
        for x in range(r):
            a = zero(n)
            a[p::2] = w[d-1:, x]
            b = zero((n+1)//2)
            b[:u] = list(power(x, u))[::-1]
            c = zero(n-k)
            c[np.array(ids)-k] = list(power(x, d))
            terms.append((a, b, c))
    # Coefficient-level tensor proof on the full bilinear domain.
    got = zero(n, (n+1)//2, n-k)
    for a, b, c in terms:
        got ^= mul(mul(a[:, None], b)[..., None], c)
    for s in range(k, n):
        for j in range(s//2+1):
            got[s-2*j, j, s-k] ^= 1
    assert not got.any()
    return terms


@cache
def dualrow(scale, sq):
    co = []
    for i in range(24):
        w = 1 << i
        co.append(km(scale, km(w, w) if sq else w))
    return [sum(((v >> j) & 1) << i for i, v in enumerate(co)) for j in range(24)]


def extend(vec, form, sq):
    return sum(combine(dualrow(int(w), sq), form) << (24*i)
               for i, w in enumerate(vec) if w)


def network(n, k):
    """Each parity/AND/multi-target is conjugate by CX to precisely one CCX."""
    out = []
    h = (n+1)//2
    for a, b, c in transpose(n, k):
        for mask, w in tensor():
            x = extend(a, mask, False)
            y = extend(b, mask, True) << (24*n)
            z = sum(km(int(v), w) << (24*i) for i, v in enumerate(c) if v) << (24*(n+h))
            assert x and y and z and not (x & y or y & z or x & z)
            out.append((tuple(bits(x)), tuple(bits(y)), tuple(bits(z))))
    return out


def pack(a):
    flat = a.reshape(-1, a.shape[-1])
    out = []
    for row in flat:
        for i in range(12):
            out.append(int.from_bytes(np.packbits((row >> i) & 1, bitorder='little'), 'little'))
    return out


def parity(state, ii):
    z = 0
    for i in ii:
        z ^= state[i]
    return z


def gates(state, net):
    for a, b, c in net:
        # Fan in each control to its first wire. Fan out the pre-toggle
        # pivot to its other targets. CCX. Invert all three CX stars.
        add = parity(state, a) & parity(state, b)
        for k in c:
            state[k] ^= add


class GateProbe:
    """Isolate one 17-coefficient projection (18,27,35). No oracle gates."""
    def __init__(self):
        self.parts = []
        self.after = []
        self.counts = Counter()
        self.cases = 0
        self.hashes = [hashlib.sha256() for _ in range(3)]
        self.net = network(17, 9)
        assert len(self.net) == 23*99
        self.cx = 2*sum(len(a)+len(b)+len(c)-3 for a, b, c in self.net)
        self.witness = False

    def add(self, i, n, k, den, c, m, z, y, delta):
        if (i, n) != (18, 17):
            return
        assert k == 9
        # Isolated port. A spectator last digit to cover all 840 wires.
        part = np.concatenate((m, z, y, den[:1]))
        self.parts.append(part)
        self.after.append(y ^ delta)
        self.cases += y.shape[-1]

    def flush(self, label):
        if not self.parts:
            return
        data = np.concatenate(self.parts, axis=2)
        want = np.concatenate(self.after, axis=2)
        self.parts.clear()
        self.after.clear()
        lanes = data.shape[-1]
        self.counts[label] += lanes
        dest = 24*(17+9)
        v = pack(data)
        assert len(v) == 840
        init = list(v)
        exp = init.copy()
        exp[dest:dest+192] = pack(want)
        gates(v, self.net)
        assert v == exp
        sample = tuple(range(dest, dest+192, 7))
        phase = parity(v, sample)
        if not self.witness and init != v:
            # Drop a live term on a copy: its changed target must be detected.
            for a, b, u in self.net:
                val = parity(v, a) & parity(v, b)
                if val:
                    wrong = list(v)
                    for index in u:
                        wrong[index] ^= val
                    assert wrong != exp
                    self.witness = True
                    break
        gates(v, reversed(self.net))
        assert v == init and phase == parity(exp, sample)
        self.hashes[0].update(canonical(data))
        self.hashes[1].update(canonical(want))
        self.hashes[2].update(phase.to_bytes((lanes+7)//8, 'little'))

    def report(self):
        assert self.witness and sum(self.counts.values()) == self.cases
        full = sum(s//2+1 for s in range(9, 17))
        return dict(scope='Isolated XOR of [t^9..16] M*z^2 with 17 M words, 9 z words, '
                          '8 targets and a spectator. Forming M,z and retaining the prefix excluded.',
                    interval=[18, 27, 35], verified_rows=dict(self.counts), rows=self.cases,
                    peak_Q=840, active_Q=816, HMR=0, sign_lane_pairs=0,
                    CX_each_way=self.cx, forward_T=len(self.net), return_T=len(self.net),
                    total_T=2*len(self.net), direct_products_in_E=full,
                    direct_arithmetic_both_T=2*full*99, tensor_products=len(self.net)//99,
                    gf24_basis_checks=576, omitted_live_term_detected=self.witness,
                    input_sha=self.hashes[0].hexdigest(), target_sha=self.hashes[1].hexdigest(),
                    phase_sha=self.hashes[2].hexdigest(), failed_values=0, failed_return=0,
                    failed_phases=0, unclean_scratch=0)


def probes():
    # 2-adic splitting theorem tested on arbitrary partial tapes, including
    # zeros inside a block, trailing zeros, and windows with no completion.
    gen = np.random.default_rng(763129)
    d = gen.integers(0, 4096, (35, 2, 1536), dtype=Z)
    mask = gen.integers(0, 5, (35, 1536)) < 2
    d *= (~mask)[:, None, :]
    d[:, :, 0] = 0
    for i in range(35):
        d[:i, :, i+1] = 0
        d[i, 0, i+1] = 1
        d[i+1:, :, i+1] = 0
    u = Walk(d, True)
    equal(Walk(u.x, False).x, d)
    # Verify a different parenthesization of exactly the same translations.
    def other(i, n):
        return max(1, n//3)
    v = Walk(u.x, False, split=other)
    equal(v.x, d)
    equal(Walk(d, True, split=other).x, u.x)
    equal(restore(mixed(u.x)[0]), u.x)
    assert (u.mode < 0).any()
    return dict(rows=d.shape[-1], two_parenthesizations=True, incomplete_exit=int((u.mode < 0).sum()),
                failed=0, sha=hashlib.sha256(canonical(d)).hexdigest())


def check_inputs():
    oracle = receipt(28, 'linked4')['physical']
    assert oracle['total_T'] == 211421 and oracle['peak_Q'] == 876
    data = np.load(LAB / 'free_width_arch_06/tmp/tape.npy', mmap_mode='r', allow_pickle=False)
    assert data.shape == (103078, 141) and data.dtype == Z
    sharp = synthetic()
    hashes = receipt(13, 'odd')['cohorts']
    assert hashlib.sha256(canonical(sharp)).hexdigest() == hashes['synthetic']['hashes']['raw']
    # Preserve the R28 orientation. For the directed R13 family only, apply
    # the inverse public wiring first so the prescribed jumps survive it.
    sources = [('historical', data[102400:102414, :70]),
               ('directed', data[102414:, :70]),
               ('forced_odd', ROOT[sharp[::-1]].T),
               ('fresh_R28', fresh().T),
               ('zero', zero(1, 70)),
               ('weighted', data[:102400, :70])]
    gate = GateProbe()
    reports = {}
    for name, src in sources:
        hist, cross = Counter(), Counter()
        jumping = stops = 0
        hh = {s: hashlib.sha256() for s in ('raw', 'jets', 'tape', 'mixed', 'back')}
        for start in range(0, len(src), 2048):
            raw = np.ascontiguousarray(src[start:start+2048].T, dtype=Z)
            x = lin(bases()[0], SQ[raw[::-1]]).reshape(N, 2, -1)
            p, t, hit, crosses = mixed(x, gate.add)
            ref, spans, end = reference(x)
            equal(t, ref)
            equal(p[:4], x[:4])
            equal(p[4:], ref[4:])
            r = restore(p)
            equal(r, x)
            back = ROOT[lin(bases()[1], r.reshape(70, -1))][::-1]
            equal(back, raw)
            hist.update(spans)
            cross.update(crosses)
            jumping += int(hit.sum())
            stops += int((end < N).sum())
            for key, obj in zip(hh, (raw, x, t, p, back), strict=True):
                hh[key].update(canonical(obj))
            if len(gate.parts) >= 8 or start+2048 >= len(src):
                gate.flush(name)
            if name == 'weighted' and (start+2048) % 20480 == 0:
                print('weighted', start+2048, flush=True)
        s = {k: v.hexdigest() for k, v in hh.items()}
        assert s['raw'] == s['back']
        if name in hashes:
            assert s['raw'] == hashes[name]['hashes']['raw']
        if name == 'forced_odd':
            assert set(hist) == set(range(1, 36, 2)) and s['tape'] == hashes['synthetic']['hashes']['tape']
        if name == 'fresh_R28':
            assert jumping == receipt(28, 'fresh')['counts']['simple_excluded']
        if name == 'weighted':
            assert s['raw'] == oracle['raw_sha']
            assert s['tape'] == oracle['reference_tape_sha'] and s['mixed'] == oracle['source_sha']
            assert not jumping
        reports[name] = dict(rows=len(src), jumping=jumping, stops=stops, block_lengths=dict(hist),
                             splits=dict(cross), hashes=s, failed_values=0, failed_return=0)
        print(name, len(src), jumping, dict(hist), flush=True)
    return reports, gate.report()




# Exact arithmetic specifications of two schedules, not estimates of hidden work.
# A price is a hypothetical primitive count. No implicit charging for clearing.
F_COST, E_COST, INV_COST = 42, 99, 228


def rank(n, k):
    return sum(u + len(v)-1 for _, v, u in windows(n, k))


def lift_cost(h):
    if h == 1:
        return 0
    q = (h+1)//2
    return lift_cost(q) + rank(h, q)


def node_cost(i, n, k):
    j = i+k
    if n == 2:
        # u=1/(f_i f_{i+1}), [t] inv(F_i F_{i+1}) =
        # r_{i+1}^2 * (bar(d_i) + inv(d_{i-1})), r_0=1.
        return Counter(middle=E_COST)
    h = (n+1)//2
    c = Counter(middle=E_COST*rank(n, k), half_lift=E_COST*lift_cost(h))
    # Local C is the continuant of the last k-1 digits of the k digits.
    c['local_C'] = sum((p+1)*F_COST for p in range(2, k))
    # Two options: multiply full homogeneous polynomials at base points,
    # or compute the low parts directly in the extension.
    d = 0 if i == 0 else (i+j+1)*F_COST
    m = 0 if k == 1 else 2*j*F_COST
    tr_d = (2*n-1)*E_COST
    tr_m = 0 if k == 1 else (n+min(n,k)-1)*E_COST
    choices = [(d, min(m, tr_m)), (tr_d, tr_m)]
    c['denominator_product'], c['numerator_product'] = min(choices, key=sum)
    if i and k > 1:
        c['inverse_constant'] = E_COST
    return c


@cache
def best(i, n):
    if n == 1:
        return 0, 0
    return min((sum(node_cost(i, n, k).values()) + best(i, k)[0] + best(i+k, n-k)[0], k)
               for k in range(1, n))


def split_dp(i, n):
    return best(i, n)[1]


def split_balanced(i, n):
    return (n+1)//2


def subprogram(size, partition):
    c = Counter()
    details = []
    def visit(i, n):
        if n == 1:
            return
        k = partition(i, n)
        j = i+k
        visit(i, k)
        step = node_cost(i, n, k)
        c.update(step)
        details.append(dict(i=i, j=j, end=i+n, subtotal_T=sum(step.values())))
        visit(j, n-k)
    visit(0, size)
    # All f_i through i=size-1. Full polynomial values also provide the
    # leading extension words. Leading inverses r_{i+1}=f_i u_i.
    c['prefix_F'] = sum((a+1)*F_COST for a in range(2, size))
    c['leaf_product'] = (size-1)*E_COST
    c['leaf_inverse'] = size*INV_COST
    c['inverse_ladder'] = max(0, size-2)*E_COST
    return c, details


def pricing(partition):
    rows, route = subprogram(35, partition)
    short, short_route = subprogram(4, partition)
    # Forward: full tree and inverse four. Return: four and inverse full.
    one = rows + short
    both = {k: 2*v for k,v in one.items()}
    subtotal = sum(both.values())
    panels = {k: both[k] for k in ('middle', 'half_lift', 'leaf_product', 'leaf_inverse',
                                     'inverse_ladder', 'inverse_constant') if k in both}
    return dict(both_by_family=both, forward_arithmetic_T=subtotal//2,
                return_arithmetic_T=subtotal//2, total_arithmetic_T=subtotal,
                above_budget_T=subtotal-100345, subtotal_without_F_C_D_M_T=sum(panels.values()),
                remaining_before_F_C_D_M_T=100345-sum(panels.values()),
                fixed_tree=route, four_position_tree=short_route)


def certs():
    # Test the tensors and the scalar shortcuts used for pricing.
    limits = []
    for split in (split_balanced, split_dp):
        for size in (4, 35):
            for spec in subprogram(size, split)[1]:
                n = spec['end']-spec['i']
                k = spec['j']-spec['i']
                while n > 1:
                    limits.append((n, k))
                    n = (n+1)//2
                    k = (n+1)//2
    for n, k in sorted(set(limits)):
        assert len(transpose(n, k)) == rank(n, k)
    g = np.random.default_rng(7631291)
    raw = g.integers(0, 4096, (35, 2, 384), dtype=Z)
    raw[:, 0] |= 1
    # Redundant arithmetic cross-check, independent of the operation counts.
    data = Walk(raw, True, split=split_dp).x
    ref = []
    for key in (split_balanced, split_dp):
        def probe(i, n, k, den, c, m, z, y, delta):
            assert not c[k:].any()
            # Literal quotient: no use of z, square lift or transposition.
            q = np.empty_like(den)
            v = recip(den[0])
            q[0] = times(v, c[0])
            for s in range(1, n):
                q[s] = times(v, c[s] ^ xorprod(q[:s], den[1:s+1][::-1]))
            equal(delta, q[k:])
            if n == 2:
                rho = recip(raw[i-1]) if i else np.zeros_like(v)
                r = np.zeros_like(v)
                r[0] = 1
                for d in raw[:i+1]:
                    r = times(r, recip(d))
                equal(delta[0], times(square(r), bar(raw[i]) ^ rho))
            ref.append(len(y))
        t = Walk(data, False, probe=probe, split=key).x
        equal(t, raw)
        equal(Walk(t, True, split=key).x, data)
    return dict(shape_tensors=[list(t) for t in sorted(set(limits))],
                schoolbook_cross_checks=len(ref)*384, failed=0)


def write(name, obj):
    (HERE/name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
                           + '\n', encoding='utf-8')


def main():
    projected = dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
        budget_T=100345, width_limit_Q=876, linked_R28_T=211421,
        model='All 35 digits active and simple. Counts only arithmetic under retained '
              'endpoints. Not a complete reversible circuit or lower bound.',
        prices=dict(F=F_COST, E=E_COST, inverse_E=INV_COST, public_binary_linear=0),
        balanced=pricing(split_balanced), optimized=pricing(split_dp),
        missing=['Reversible preparation of F,C,D,M,z within the wire budget and cleanup',
                 'Coherent zero-run and continuation counter, polynomial dilation and choices',
                 'Register schedule, HMR signs beyond the isolated shear and integration with R28',
                 'General odd-jump column and S3 singular handling'])
    for which in ('balanced', 'optimized'):
        row = projected[which]
        print(which, row['both_by_family'], row['total_arithmetic_T'],
              row['subtotal_without_F_C_D_M_T'], flush=True)
    tested = certs()
    arbitrary = probes()
    samples, component = check_inputs()
    v = dict(scope='Reversible word experiment from 70 raw moments and isolated gate primitive',
             samples=samples, total_rows=sum(r['rows'] for r in samples.values()),
             reverse_input='Only 4 original jets and 31 tape digits', arbitrary_tapes=arbitrary,
             tensor_tests=tested, gate=component, matched_R28_mixed=True, verified_new_score=False)
    doc = dict(VERIFIED=v, PROJECTED=projected)
    hand = dict(build=False, net_saving=None, new_score=None, full_T=None, full_Q=None,
        scope='Extracție pe cuvinte cu tăieturi în salturi și proiecție izolată pe porți.',
        word_rows=v['total_rows'], weighted=samples['weighted'], isolated_gate=component,
        budget_T=100345, projected_regular_arithmetic_T=projected['optimized']['total_arithmetic_T'],
        assumptions=projected['model'], missing=projected['missing'],
        functions=['mixed(jets)', 'restore(port)', 'apply_row', 'transpose(n, k)', 'network(17, 9)'])
    write('receipt.json', doc)
    write('handoff.json', hand)
    print('VERIFIED', v['total_rows'], component['total_T'], component['peak_Q'],
          samples['weighted']['hashes']['mixed'], flush=True)


if __name__ == '__main__':
    main()
