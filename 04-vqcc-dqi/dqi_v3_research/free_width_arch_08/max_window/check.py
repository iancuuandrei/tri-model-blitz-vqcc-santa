# SPDX-License-Identifier: Apache-2.0
r"""One eight-output window on word ports. Run python -I -B ..\guard.py check.py.
GF operations, reference reader and wire order from the local Apache-2.0 rounds.
"""
from pathlib import Path
from collections import Counter
from functools import lru_cache
import hashlib
import json
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eight as j
from rows35 import wire_layout

np, mul, sq, eq = j.np, j.mul, j.sq, j.eq
HERE = Path(__file__).resolve().parent
PORTS = wire_layout()[1]
BASE = {9: (13224, 960), 17: (17640, 1728), 25: (22056, 2496)}
SAMPLE = 5120
memo = lru_cache(maxsize=None)


class Meter:
    """One lane of a word program. All input-dependent products pass through M."""
    def __init__(self, size):
        self.size = size
        self.products = Counter()
        self.inverses = Counter()

    def M(self, tag, a, b):
        y = mul(a, b)
        assert y.shape[-1] == self.size
        self.products[tag] += y.size // self.size
        return y

    def I(self, tag, x):
        assert x.shape == (self.size,) and x.all()
        self.inverses[tag] += 1
        return j.I[x]

    def record(self):
        return dict(M=sum(self.products.values()), I=sum(self.inverses.values()),
                    products=dict(self.products), inverses=dict(self.inverses))


@memo
def vdm(n):
    z = np.arange(n, dtype=np.int32)
    U = np.ones((n, n), np.int32)
    for i in range(1, n):
        U[:, i] = mul(z, U[:, i - 1])
    W = np.hstack((U, np.eye(n, dtype=np.int32)))
    for i in range(n):
        assert W[i, i]
        W[i] = mul(W[i], j.I[W[i, i]])
        lead = W[:, i].copy()
        lead[i] = 0
        W ^= mul(lead[:, None], W[i])
    eq(W[:, :n], np.eye(n, dtype=np.int32))
    return U, W[:, n:]


@memo
def lut(r, k, key):
    # Fixed linear maps over GF(2). Two six-bit tables, xor by word.
    mat = np.frombuffer(key, np.int32).reshape(r, k)
    half = np.arange(64, dtype=np.int32)
    arg = np.concatenate((half, half << 6))
    return mul(mat.T[:, None, :], arg[None, :, None]).astype(np.uint16)


def lin(mat, x):
    r, k = mat.shape
    assert len(x) == k and mat.dtype == np.int32
    if r * k <= 12:
        return np.bitwise_xor.reduce(mul(mat[:, :, None], x[None, :, :]), axis=1)
    tab = lut(r, k, mat.tobytes())
    ans = np.zeros((x.shape[1], r), dtype=np.uint16)
    buf = np.empty_like(ans)
    for row, u in zip(tab, x):
        np.take(row, u & 63, axis=0, out=buf, mode='clip')
        ans ^= buf
        np.take(row, 64 + (u >> 6), axis=0, out=buf, mode='clip')
        ans ^= buf
    return ans.T.astype(np.int32)


def poly(met, tag, a, b, low=None):
    """All coefficients, possibly with the product at zero already available."""
    n = len(a) + len(b) - 1
    U, W = vdm(n)
    u = U[int(low is not None):]
    v = met.M(tag, lin(u[:, :len(a)], a), lin(u[:, :len(b)], b))
    return lin(W, v if low is None else np.vstack((low, v)))


def middle(met, tag, a, b, start, width):
    """[a*b]_{start,width}. Transpose interpolation on b, allowing zero pads."""
    p = len(a)
    n = p + width - 1
    U, W = vdm(n)
    left = start + 1 - p
    lo, hi = max(0, left), min(left + n, len(b))
    assert 0 <= lo < hi
    w = lin(W[lo - left:hi - left].T, b[lo:hi])
    v = met.M(tag, lin(U[:, :p], a[::-1]), w)
    return lin(U[:, :width].T, v)


def peel(met, tag, d, q, iq):
    """Divide the reversed d by q. f0*q1 is also the zero-point product."""
    L = met.M(tag, d[0], iq)
    h = met.M(tag, L, q[1])
    f = np.stack((L, met.M(tag, d[1] ^ h, iq)))
    if len(q) == 2:
        prev = np.ones_like(q[:1])
    else:
        prev = d[2:] ^ poly(met, tag, f, q[1:], h)[1:]
    return f, prev


def mirror(met, A, B, audit):
    """Reconstruct the required cofactor, never a moment, from this port alone."""
    m = len(B)
    d, q = A, B
    v, w = np.ones_like(A[:1]), None
    for i in range(m, 1, -1):
        inv = met.I('old_heads', q[0])
        f, prev = peel(met, 'old_descent', d, q, inv)
        if i == m:
            nxt = f
        else:
            nxt = poly(met, 'reverse_column', f, v)
            nxt[2:] ^= w
        if audit is not None:
            audit['d'][i - 2] = prev
            audit['f'][i] = f
            if m == 9 and i < m:
                audit['column'][m + 1 - i] = nxt
        d, q, w, v = q, prev, v, nxt
    return v


def stripes(d, h, n):
    # K=A K^2. The short operand can be A_even/odd even if the band in K^2
    # spans more positions. Total cost in each stripe is p + width - 1.
    for e in (0, 1):
        z = range(h + (h - e) % 2, n, 2)
        if z:
            p = 1 + min((d - e) // 2, z[-1] // 2)
            yield e, z, p


@memo
def plan(d, n):
    if n == 1:
        return 0, (1,)
    opts = []
    for h in range((n + 1) // 2, n):
        prev, cuts = plan(d, h)
        extra = sum(p + len(z) - 1 for _, z, p in stripes(d, h, n))
        opts.append((prev + extra, cuts + (n,)))
    return min(opts)


def reciprocal(met, A, ik, n):
    d = len(A) - 1
    K = j.blank(n, met.size)
    K[0] = ik
    _, cuts = plan(d, n)
    for h, stop in zip(cuts, cuts[1:]):
        b = sq(K[:h])
        for e, z, p in stripes(d, h, stop):
            v = middle(met, 'reciprocal', A[e::2][:p], b, z[0] // 2, len(z))
            K[z.start:stop:2] = v
    return K


def projection(met, A, B, packet, audit):
    m = len(B)
    V = mirror(met, A, B, audit)
    K = reciprocal(met, A, packet, 2 * m + 8)
    delta = middle(met, 'tail_V_over_A', V, K, 2 * m, 8)
    C = middle(met, 'head_B_over_A', B[:6], K, 0, 6)
    return V, K, delta, C.reshape(3, 2, -1)


def feedback(met, t, C, pivots, state):
    if t == 0:
        return 0
    if t == 1:
        return C[0]
    if t == 2:
        p = sq(pivots[1])
        # Two simultaneous pairs, including the term used only at pivot four.
        state[:] = [np.stack([middle(met, 'shared_p', p, C[:, e], 1, 2)
                              for e in (0, 1)], axis=1)]
        return state[0][0]
    q = sq(pivots[2])
    return C[0] ^ np.bitwise_xor.reduce(
        met.M('shared_q', q[:, None], state[0][::-1]), axis=0)


def cut(met, left, right, T, packet, back, witness):
    # On reverse, left and right are D,Q. There is no forward state argument.
    m = len(right) - (4 if back else 0)
    d = {3: right, 4: left} if back else {-1: right, 0: left}
    f, inv, Y = {}, {}, {}
    if back:
        inv[4] = packet
        for t in range(3, -1, -1):
            inv[t] = met.I('new_heads', d[t][0])
            f[t], d[t - 1] = peel(met, 'rows', d[t + 1], d[t], inv[t])
            y0 = met.M('pivot', d[t][0], inv[t + 1])
            Y[t] = np.stack((y0, met.M('pivot', f[t][1], sq(y0))))
        packet = inv[0]
    A, B = d[0], d[-1]
    audit = dict(d={m: A, m - 1: B}, f={}, column={}) if witness else None
    V, K, delta, C = projection(met, A, B, packet, audit)
    X = j.blank(8, met.size) if back else T ^ delta
    pairs = X.reshape(4, 2, -1)
    state = []
    for t in range(4):
        correction = feedback(met, t, C, f, state)
        row = d[t]
        start = int(back)
        if t >= start:
            correction = correction ^ np.bitwise_xor.reduce(met.M(
                'row_head_X', sq(row[start:t + 1])[:, None], pairs[t - start::-1]), axis=0)
        if back:
            pairs[t] = met.M('row_head_X', sq(inv[t]), Y[t] ^ correction)
        else:
            Y[t] = correction
            L = met.I('pivot', Y[t][0])
            f[t] = np.stack((L, met.M('pivot', sq(L), Y[t][1])))
            d[t + 1] = poly(met, 'rows', f[t], row)
            d[t + 1][2:] ^= d[t - 1]
    if back:
        result = (A, B, X ^ delta, packet)
    else:
        result = (d[4], d[3], None, met.I('new_heads', d[4][0]))
    trace = dict(d=d, f=f, Y=Y, V=V, K=K, C=C, X=X, delta=delta, audit=audit)
    return result, trace


def indices(k):
    return tuple([w[0] // 12 for w in group] for group in PORTS[k])


def apply_port(port, m, back=False, witness=False):
    a, b, t = indices(m)
    d, q, suffix = indices(m + 4)
    assert t[8:] == suffix == list(range(2 * m + 9, 71))
    assert sorted(d + q) == sorted(a + b + t[:8]) == list(range(2 * m + 9))
    out = port.copy()
    lanes = np.flatnonzero(port[71])
    if not len(lanes):
        return out, None, None
    def take(ix):
        return port[np.ix_(ix, lanes)]
    met = Meter(len(lanes))
    if back:
        res, trace = cut(met, take(d), take(q), None, port[72, lanes], True, witness)
        out[np.ix_(a + b + t[:8], lanes)] = np.vstack(res[:3])
    else:
        res, trace = cut(met, take(a), take(b), take(t[:8]), port[72, lanes], False, witness)
        out[np.ix_(d + q, lanes)] = np.vstack(res[:2])
    out[72, lanes] = res[3]
    return out, trace, met.record()


def dot(x, y):
    assert x.shape == y.shape
    return np.bitwise_xor.reduce(mul(x, y).reshape(-1, x.shape[-1]), axis=0)


def adjoint(trace, lamps):
    # The d_t and the two quotient factors p,q are FIXED in this linear map.
    # This is not a derivative of the adaptive pivots and not the inverse cut.
    d, f = trace['d'], trace['f']
    K, V = trace['K'], trace['V']
    m, n = V.shape
    met = Meter(n)
    xb = j.blank(8, n).reshape(4, 2, n)
    for t in range(4):
        xb[:t + 1] ^= met.M('row_head_X', sq(d[t][t::-1])[:, None], lamps[t])
    xb = xb.reshape(8, n)
    rb = met.M('shared_q', sq(f[2][::-1])[:, None], lamps[3])
    rb[0] ^= lamps[2]
    p = sq(f[1][::-1])
    cb = np.stack([poly(met, 'shared_p', p, rb[:, e]) for e in (0, 1)], axis=1)
    cb[0] ^= lamps[1] ^ lamps[3]
    cb = cb.reshape(6, n)
    common = met.record()
    vb = middle(met, 'tail_V_over_A', xb, K[::-1], 7, m)
    bb = middle(met, 'head_B_over_A', cb, K[::-1], len(K) - 1, 6)
    other = Meter(n)
    kb = j.blank(len(K), n)
    kb[m + 1:] = poly(other, 'tail_V_over_A', V[::-1], xb)
    kb[:6] = poly(other, 'head_B_over_A', d[-1][:6][::-1], cb)[5:]
    lhs = dot(lamps, np.stack([trace['Y'][i] for i in range(4)]))
    residual = lhs ^ dot(xb, trace['X'] ^ trace['delta'])
    eq(residual, dot(vb, V) ^ dot(bb, d[-1][:6]))
    eq(residual, dot(kb, K))
    assert met.record()['M'] == common['M'] + other.record()['M'] == m + 48
    return dict(common_M=common['M'], one_side_M=met.record()['M'],
                both_sides_M=met.record()['M'] + other.record()['M'])


def check_other_order(A, log):
    # Independent parenthesization (A V) K^2. The low reciprocal is recomputed.
    m = len(A) - 1
    met = Meter(A.shape[1])
    K = reciprocal(met, A, j.I[A[0]], m + 4)
    numer = poly(met, 'AV', A, log['V'])
    delta = np.stack([middle(met, 'two_parities', numer[e::2], sq(K), m, 4)
                      for e in (0, 1)], axis=1).reshape(8, -1)
    C = middle(met, 'head_B_over_A', log['d'][-1][:6], K, 0, 6)
    eq(C, log['C'].reshape(6, -1))
    eq(delta, log['delta'])
    return met.record()


def reference(m, src, sel, A, B, D, Q):
    a, b, _ = indices(m)
    d, q, _ = indices(m + 4)
    ix = np.flatnonzero(sel)
    port = j.blank(73, src.shape[1])
    port[0] = 1
    port[1:71] = src
    port[71] = sel
    end = port.copy()
    port[np.ix_(a + b, ix)] = np.vstack((A, B))
    port[72, ix] = j.I[A[0]]
    end[np.ix_(d + q, ix)] = np.vstack((D, Q))
    end[72, ix] = j.I[D[0]]
    return port, end


def check_trace(m, v, sel, A, B, T, fw, bw):
    S = v['S'][:, sel]
    for key in ('X', 'C', 'K', 'delta', 'V'):
        eq(fw[key], bw[key])
    for t in range(4):
        eq(fw['f'][t], v['f'][m + t][:, sel])
        eq(fw['f'][t], bw['f'][t])
        eq(fw['Y'][t], bw['Y'][t])
        eq(fw['d'][t], bw['d'][t])
    hist = j.blank(m, A.shape[1])
    for i in range(m):
        hist[i:] ^= mul(A[i], S[:m - i])
    eq(hist, fw['V'])
    # Independent eight raw moments projected against A.
    E = np.stack([np.bitwise_xor.reduce(mul(A, S[m + k:2 * m + 1 + k][::-1]),
                                             axis=0) for k in range(8)])
    eq(fw['X'], j.ag.solve(E, A, 8))
    eq(fw['C'].reshape(6, -1), j.ag.solve(B[:6], A, 6))
    eq(fw['X'], fw['delta'] ^ T)
    if fw['audit'] is not None:
        for i in range(2, m + 1):
            eq(fw['audit']['f'][i], v['f'][i - 1][:, sel])
            eq(fw['audit']['f'][i], bw['audit']['f'][i])
        for i in range(1, m + 1):
            eq(fw['audit']['d'][i], bw['audit']['d'][i])
        for i, x in fw['audit']['column'].items():
            eq(x, bw['audit']['column'][i])


def witness_parts(m, port, end, log):
    d, f, u = (log['audit'][k] for k in ('d', 'f', 'column'))
    rows = {**d, **{m + i: log['d'][i] for i in range(1, 5)}}
    grants = np.vstack([j.I[rows[i][0]] for i in range(1, m + 5)] +
                       [log['f'][i][0] for i in range(4)])
    parts = dict(port=port[:71], grants=grants, destination=end[:2 * m + 9])
    if m == 25:
        parts['old_1_to_20'] = np.vstack([d[i] for i in range(1, 21)])
        parts['D21_head'] = d[21][:4]
    else:
        parts['old_1_to_m_minus_2'] = np.vstack([d[i] for i in range(1, m - 1)])
        parts['new_first_two_rows'] = np.vstack((rows[m + 1], rows[m + 2]))
        parts['X_C'] = np.vstack((log['X'], log['C'].reshape(6, -1)))
        if m == 9:
            parts['old_f2_to_f9'] = np.vstack([f[i] for i in range(2, 10)])
            parts['reverse_continuants_2_to_8'] = np.vstack([u[i] for i in range(2, 9)])
            parts['K1_to_K12'] = log['K'][1:13]
    return parts


def rank_certificate(m, chunks):
    # Both starts use the same suffix and grants. Complete rank of the union
    # proves the two incremental ranks at once, by exchanging port prefixes.
    basis = {SAMPLE - 1: (1 << SAMPLE) - 1}
    stages = {}
    for key in chunks[0]:
        rows = np.hstack([c[key] for c in chunks])
        assert rows.shape[1] == SAMPLE
        start = len(basis)
        for word in rows:
            planes = np.packbits((word[None, :] >> np.arange(12)[:, None]) & 1,
                                 axis=1, bitorder='little')
            for packed in planes:
                x = int.from_bytes(packed.tobytes(), 'little')
                while x:
                    k = x.bit_length() - 1
                    prev = basis.get(k)
                    if prev is None:
                        basis[k] = x
                        break
                    x ^= prev
        stages[key] = dict(words=len(rows), rank=len(basis), gain=len(basis) - start,
                           sha256=j.sha(rows.T.astype('<u2')))
        assert len(basis) - start == 12 * len(rows), (key, stages)
    initial = stages['grants']['rank']
    minimum = (len(basis) - initial) // 12
    assert minimum == {9: 169, 17: 231, 25: 293}[m]
    return dict(weighted_active=SAMPLE, initial_rank_each=initial, final_rank=len(basis),
                minimum_M_each=minimum, stages=stages)


def run(m):
    local, floor = BASE[m]
    hashes = {s: hashlib.sha256() for s in
              ('input', 'output', 'control', 'in_packet', 'out_packet', 'X_C', 'pivots')}
    cohorts = {k: 0 for k in j.COHORTS if k != 'all'}
    n = active = defect = last_zero = 0
    ledger, chunks = None, []
    rng = np.random.default_rng(108000 + m)
    need = SAMPLE
    for pos, v, sel, A, B, T, D, Q in j.batches8(m, size=4096):
        port, end = reference(m, v['S'], sel, A, B, D, Q)
        ix = np.flatnonzero(sel)
        take = min(need, len(ix))
        out, fw, fc = apply_port(port, m, witness=bool(take))
        eq(out, end)
        # New call on the output alone. No taps, previous packets or snapshots.
        restored, bw, bc = apply_port(out, m, back=True, witness=bool(take))
        eq(restored, port)
        for key, block in (('input', port[:71]), ('output', out[:71]),
                           ('control', out[71:72]), ('in_packet', port[72:]),
                           ('out_packet', out[72:])):
            hashes[key].update(j.canonical_bytes(block))
        n += len(sel)
        active += len(ix)
        defect += j.pop(A[-1] == 0)
        last_zero += j.pop(B[-1] == 0)
        for name in cohorts:
            sl = j.COHORTS[name]
            cohorts[name] += j.pop((pos + ix >= sl.start) & (pos + ix < sl.stop))
        if not len(ix):
            continue
        check_trace(m, v, sel, A, B, T, fw, bw)
        lamps = rng.integers(0, 4096, size=(4, 2, len(ix)), dtype=np.int32)
        adj = adjoint(fw, lamps)
        alt = check_other_order(A, fw)
        costs = dict(forward=fc, reverse=bc, alternative_K_and_quotients=alt, adjoint=adj)
        if ledger is None:
            ledger = costs
        assert ledger == costs
        if take:
            assert pos + ix[take - 1] < 102400
            pieces = witness_parts(m, port[:, ix], out[:, ix], fw)
            chunks.append({k: x[:, :take].astype(np.uint16) for k, x in pieces.items()})
            need -= take
            del pieces
        hashes['X_C'].update(j.canonical_bytes(np.vstack((fw['X'], fw['C'].reshape(6, -1)))))
        hashes['pivots'].update(j.canonical_bytes(np.vstack([fw['f'][i] for i in range(4)])))
        del fw, bw, out, restored
    assert n == 103078 and active == sum(cohorts.values()) and not need
    history = m * m + 3 * m - 7
    rec, cuts = plan(m, 2 * m + 8)
    alt_rec, alt_cuts = plan(m, m + 4)
    for back, tag in enumerate(('forward', 'reverse')):
        w = ledger[tag]
        assert w['products']['old_descent'] + w['products']['reverse_column'] == history
        assert w['products']['reciprocal'] == rec
        assert w['M'] == history + rec + 5 * m + 66 + 8 * back, (m, ledger)
        assert w['I'] == m + 4 - back
    assert ledger['alternative_K_and_quotients']['M'] == alt_rec + 4 * m + 17
    proof = rank_certificate(m, chunks)
    row = dict(m=m, degree_out=m + 4, cases=n, active=active, bypass=n - active,
               active_by_cohort=cohorts, A_last_zero=defect, B_last_zero=last_zero,
               errors_forward=0, errors_reverse=0, errors_adjoint=0, errors_alternative=0,
               hashes={k: h.hexdigest() for k, h in hashes.items()},
               arithmetic=ledger, cuts=list(cuts), alternative_cuts=list(alt_cuts),
               descent_and_column_M_each=history, K_and_quotients_M_each=rec + m + 18,
               projection_and_adjoint_shared_module_M_each=m + 48,
               rank_certificate=proof)
    f, b = ledger['forward'], ledger['reverse']
    combined = f['M'] + b['M']
    cap = local + floor
    projected = dict(prior_local_T=local, separate_only_minimum_T=floor, target_exclusive_T=cap,
                     forward_M_only_T=42 * f['M'], reverse_M_only_T=42 * b['M'],
                     combined_M_only_T=42 * combined, above_threshold_T=42 * combined - cap,
                     max_combined_M=(cap - 1) // 42,
                     joint_projection_M_only_T=84 * (m + 48),
                     rank_family_min_T=84 * proof.get('minimum_M_each', 0),
                     history_budget_both_M=(cap - 1) // 42 - combined + 2 * history,
                     remaining_for_history_and_K_both_M=(cap - 1) // 42 - combined + 2 * (history + rec))
    print('VERIFIED', m, active, n - active, 'M/I', (f['M'], f['I']), (b['M'], b['I']),
          'K', rec, 'alt', alt_rec, 'ranks', proof.get('initial_rank_each'), proof.get('final_rank'),
          'PROJECTED', projected['combined_M_only_T'], flush=True)
    return row, projected


def save(name, value):
    path = HERE / name
    body = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    path.write_text(body, encoding='utf-8')
    assert json.loads(path.read_text(encoding='utf-8')) == value


def main():
    verified, projected = {}, {}
    for m in j.WINDOWS:
        verified[str(m)], projected[str(m)] = run(m)
    unknown = dict(gates=None, HMR=None, phase=None, scratch=None, global_Q=None)
    scope = ('DQI, GF(4096), patru trepte unitare cu control furnizat și pachet intern. '
             'Ambele sensuri pe cele 71 de cuvinte reale. Adjunctul fixează rândurile și pivoții.')
    ver = dict(scope=scope, windows=verified, **unknown)
    pr = dict(build=False, net_saving=None, windows=projected, physical_T=None, score=None,
              rate='42 T / produs variabil. Inversările numărate separat, fără preț.',
              rank_scope='Produse de corp și operații afine binare cu inversele precizate, '
                         'formând cuvintele din certificatul fiecărei ferestre.', **unknown)
    save('receipt.json', dict(VERIFIED=ver, PROJECTED=pr))
    reduced = {key: dict(active=w['active'], bypass=w['bypass'], errors=0,
                         forward=[w['arithmetic']['forward'][k] for k in ('M', 'I')],
                         reverse=[w['arithmetic']['reverse'][k] for k in ('M', 'I')],
                         minimum_M_each=w['rank_certificate']['minimum_M_each'],
                         output_sha256=w['hashes']['output']) for key, w in verified.items()}
    save('handoff.json', dict(track='max_window', scope=scope,
         verified=dict(windows=reduced, cases_each=103078, order=['M', 'I'], **unknown),
         projected=pr, missing=['Recuperare a trecutului fără familia de intermediari testată.',
         'Cost inversări, selecție coerentă, salturi, porți, fază HMR și auxiliare curate.',
         'Lățime și integrare globală.'], build=False, net_saving=None))


if __name__ == '__main__':
    main()

