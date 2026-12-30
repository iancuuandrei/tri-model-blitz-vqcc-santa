# SPDX-License-Identifier: Apache-2.0
r"""Two successive regular pivots, on words. Run via python -I -B ..\guard.py check.py."""
from pathlib import Path
import sys
import hashlib
import json
from functools import lru_cache

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import seven as j
from rows35 import wire_layout

np = j.np
sq, mul, eq = j.sq, j.mul, j.eq
HERE = Path(__file__).resolve().parent
LIMIT = 6120
SAMPLES = 5632
_, STEPS = wire_layout()


def layout(k):
    return tuple([word[0] // 12 for word in group] for group in STEPS[k])


AI, BI, TI = layout(7)
DI, QI, SI = layout(9)
assert TI[4:] == SI == list(range(19, 71))
assert sorted(AI + BI + TI[:4]) == sorted(DI + QI) == list(range(19))


def root(a):
    for _ in range(11):
        a = sq(a)
    return a


def digest(a):
    return hashlib.sha256(j.canonical_bytes(a)).hexdigest()


class Meter:
    """One variable product per result word. Frobenius and constant maps are linear."""
    def __init__(self, width):
        self.width = width
        self.cost = {}
        self.inversions = 0

    def times(self, stage, x, y):
        out = mul(x, y)
        assert out.shape[-1] == self.width
        self.cost[stage] = self.cost.get(stage, 0) + out.size // self.width
        return out

    def inv(self, x):
        assert x.shape == (self.width,) and x.all()
        self.inversions += 1
        return j.I[x]

    def ledger(self):
        return dict(products=sum(self.cost.values()), inversions=self.inversions,
                    groups=self.cost)


@lru_cache(None)
def tables(n):
    # Evaluate a product of length n+1 at 0,1,...,n. Inverse by row operations.
    values = np.arange(n + 1, dtype=np.int32)
    V = np.ones((n + 1, n + 1), np.int32)
    for i in range(1, n + 1):
        V[:, i] = mul(V[:, i - 1], values)
    X = np.hstack((V, np.eye(n + 1, dtype=np.int32)))
    for i in range(n + 1):
        assert X[i, i]
        X[i] = mul(X[i], j.I[X[i, i]])
        coeff = X[:, i].copy()
        coeff[i] = 0
        X ^= mul(coeff[:, None], X[i])
    eq(X[:, :n + 1], np.eye(n + 1, dtype=np.int32))
    return V, X[:, n + 1:]


def linear(matrix, words):
    return np.bitwise_xor.reduce(mul(matrix[:, :, None], words[None, :, :]), axis=1)


def poly(m, tag, pair, words, first=None):
    """(L + M z) times a vector. Reuse an already paid constant term if present."""
    V, Vi = tables(len(words))
    ev = V[int(first is not None):]
    products = m.times(tag, linear(ev[:, :2], pair), linear(ev[:, :-1], words))
    if first is not None:
        products = np.vstack((first, products))
    return linear(Vi, products)


def divide_row(m, tag, high, low, inv_low, terminal=False):
    """Recover the pivot and predecessor. The product at point zero serves twice."""
    L = m.times(tag, high[0], inv_low)
    h = m.times(tag, L, low[1])
    M = m.times(tag, high[1] ^ h, inv_low)
    f = np.stack((L, M))
    prev = np.ones_like(low[:1]) if terminal else (
        high[2:] ^ poly(m, tag, f, low[1:], h)[1:])
    return f, prev, h


def combine(m, a, b, e, f, g, h):
    """[a b] * [[e,f],[g,h]] over characteristic two, seven variable products."""
    def times(x, y):
        return m.times('three_pairs', x, y)
    u, w = a
    v, x = b
    c1 = times(u ^ x, e ^ h)
    c2 = times(w ^ x, e)
    c3 = times(u, f ^ h)
    c4 = times(x, g ^ e)
    c5 = times(u ^ v, h)
    c6 = times(w ^ u, e ^ f)
    c7 = times(v ^ x, g ^ h)
    return np.stack((c1 ^ c4 ^ c5 ^ c7, c2 ^ c4,
                     c3 ^ c5, c1 ^ c2 ^ c3 ^ c6))


def older(m, A, B, ik, prior_p=None):
    """Contract only levels 1..6. The level-7 term will depend directly on Q[2]."""
    a, b, ia, r = A, B, ik, A[1:]
    rows, piv, u, w, t, rem = {}, {}, {}, {}, {}, {}
    for i in range(7, 1, -1):
        ib = m.inv(b[0])
        piv[i], prev, _ = divide_row(m, 'old_rows', a, b, ib, i == 2)
        u[i] = prior_p if i == 7 and prior_p is not None else m.times('coordinates', r[0], ia)
        t[i] = m.times('coordinates', r[0], ib)
        if i < 7:
            rhs = r[1] ^ m.times('coordinates', u[i], a[1]) ^ m.times('coordinates', u[i+1], b[0])
            w[i] = m.times('coordinates', rhs, ia)
        r = r[1:] ^ m.times('remainders', t[i], b[1:])
        rem[i-1] = r
        if i > 2:
            rows[i - 2] = prev
        a, b, ia = b, prev, ib
    piv[1] = a
    u[1] = m.times('coordinates', r[0], ia)
    w[1] = m.times('coordinates', u[2] ^ m.times('coordinates', u[1], a[1]), ia)
    H = j.blank(4, m.width)
    for i in (1, 3, 5):
        H ^= combine(m, piv[i], piv[i+1], sq(u[i]), sq(w[i]), sq(u[i+1]), sq(w[i+1]))
    # These taps are for the witness only. The inverse receives no taps.
    trace = dict(rows=rows, piv=piv, u=u, w=w, t=t, rem=rem, H=H)
    return H, piv[7], u[7], trace


def pair_inv(m, pair):
    inv = m.inv(pair[0])
    return np.stack((inv, m.times('slopes', sq(inv), pair[1])))


def forward(m, A, B, T, ik):
    H, old, p, log = older(m, A, B, ik)
    K, V = np.split(m.times('scale_raw', sq(A[0]), T) ^ H, 2)
    Y = K ^ m.times('stencil', sq(p), old)
    f = pair_inv(m, Y)
    Q = poly(m, 'outgoing', f, A) ^ j.sh(B, 2)
    t, s = m.times('head', ik, Q[1:3])
    Z = (m.times('stencil', sq(f[0]), V) ^ m.times('stencil', sq(t), K)
         ^ m.times('stencil', sq(s), old))
    g = pair_inv(m, Z)
    D = poly(m, 'outgoing', g, Q) ^ j.sh(A, 2)
    log.update(K=K, V=V, p=p, q1=t, q2=s, Y=Y, Z=Z, f=f, g=g)
    return D, Q, m.inv(D[0]), log


def reverse(m, D, Q, id0):
    iq = m.inv(Q[0])
    g, A, gq1 = divide_row(m, 'return_rows', D, Q, iq)
    ik = m.inv(A[0])
    f, B, fa1 = divide_row(m, 'return_rows', Q, A, ik)
    # fa1 = f0 A1, gq1 = g0 Q1 are the same evaluations used in divide_row.
    p = m.times('coordinates', fa1, iq)
    H, old, p, log = older(m, A, B, ik, p)
    J = m.times('normalization', A[0], iq)
    Y = np.stack((J, m.times('normalization', sq(J), f[1])))
    K = Y ^ m.times('stencil', sq(p), old)
    x = m.times('normalization', A[0], id0)
    y = m.times('normalization', gq1, id0)
    z = m.times('normalization', Q[2], iq)
    V = (m.times('stencil', sq(x), g) ^ m.times('stencil', sq(y), K)
         ^ m.times('stencil', sq(z), old))
    T = m.times('scale_raw', sq(ik), np.vstack((K, V)) ^ H)
    log.update(K=K, V=V, p=p, Y=Y, f=f, g=g, y=y, z=z)
    return A, B, T, ik, log


def run(port, back):
    # Word semantics only. The external bit and the packet occupy rows 71 and 72.
    out = port.copy()
    lanes = np.flatnonzero(port[71])
    if not len(lanes):
        return out, None, None
    def read(indices):
        return port[np.ix_(indices, lanes)]
    m = Meter(len(lanes))
    inv0 = port[72, lanes]
    if back:
        A, B, T, packet, log = reverse(m, read(DI), read(QI), inv0)
        out[np.ix_(AI + BI + TI[:4], lanes)] = np.vstack((A, B, T))
    else:
        D, Q, packet, log = forward(m, read(AI), read(BI), read(TI[:4]), inv0)
        out[np.ix_(DI + QI, lanes)] = np.vstack((D, Q))
    out[72, lanes] = packet
    return out, log, m.ledger()


class BinarySpan:
    """Bit functions on a common sample. A nonlinear field product adds at most 12."""
    def __init__(self, n):
        self.basis = {n - 1: (1 << n) - 1}
        self.steps = {}

    def add(self, name, *blocks):
        n = len(self.basis)
        block = np.vstack(blocks)
        for word in block:
            for bit in range(12):
                v = int.from_bytes(np.packbits((word >> bit) & 1, bitorder='little'), 'little')
                while v:
                    k = v.bit_length() - 1
                    prev = self.basis.get(k)
                    if prev is None:
                        self.basis[k] = v
                        break
                    v ^= prev
        stop = len(self.basis)
        self.steps[name] = dict(words=len(block), added=stop-n, rank=stop, sha256=digest(block))
        return stop

    def gain(self, name):
        return self.steps[name]['added']


def words(d, i, k):
    return np.vstack([d[t] for t in range(i, k+1)])


def witnesses(raw, end, log, back):
    """First SAMPLES active weighted columns. All functions use the same positions."""
    n = SAMPLES
    def take(x):
        return x[..., :n]
    raw, end = take(raw), take(end)
    A, B, T, D, Q = raw[AI], raw[BI], raw[TI[:4]], end[DI], end[QI]
    K, V, p, q1, q2, f, g, Y, Z, H = (take(log[k]) for k in ('K','V','p','q1','q2','f','g','Y','Z','H'))
    piv = take(words(log['piv'], 1, 7)).reshape(7, 2, n)
    old = piv[6]
    rows = take(words(log['rows'], 1, 5))
    U = take(words(log['u'], 1, 7))
    W = take(words(log['w'], 1, 6))
    coords = take(words(log['t'], 2, 7))
    remainders = take(words(log['rem'], 1, 6))
    # Grant all nine row-head and nine leading-pivot inverses in either direction.
    leaders = np.vstack([take(log['rows'][i][0]) for i in range(1, 6)] + [B[0], A[0], Q[0], D[0]])
    grants = j.I[np.vstack((leaders, piv[:, 0], f[0], g[0]))]
    floors = {}
    for sense, source, target in (('forward', raw, end), ('return', end, raw)):
        span = BinarySpan(n)
        base = span.add('input_and_grants', source, grants)
        span.add('destination', target[:19])
        span.add('D1_to_D5', rows)
        span.add('pivots_2_to_9', piv[1:].reshape(12, n), f, g)
        span.add('U_and_W', U, W)
        span.add('history_pairs', H)
        span.add('t2_to_t7', coords)
        span.add('K_and_V', K, V)
        if sense == 'forward':
            span.add('two_ratios', q1, q2)
        else:
            span.add('two_ratios', take(back['y']), take(back['z']))
        endrank = span.add('remainders_1_to_6', remainders)
        assert base == 1057
        assert all(rec['added'] == 12*rec['words'] for name, rec in span.steps.items()
                   if name != 'input_and_grants')
        floors[sense] = dict(steps=span.steps, gain=endrank-base, min_M=(endrank-base+11)//12)

    # A joint bilinear module, in square-root coordinates for the residual.
    # Unlike a formal independent-variables argument, these are actual products
    # on the regular trajectories, including the dependencies t=M+pL, etc.
    left = dict(L=f[0], M=f[1], N=g[0], P=g[1], p=p, t=q1, s=q2, k=A[0], ik=raw[72])
    right = dict(A=A, Q=Q, T=root(T), V=root(V), U=root(K), W=root(old),
                 Y=root(Y[1:]), Z=root(Z[1:]))
    # Positions below the diagonal plus the diagonal in (L,t,s) x (V,U,W).
    selected = (('p','W'), ('L','V'), ('t','V'), ('t','U'),
                ('s','V'), ('s','U'), ('s','W'))
    span = BinarySpan(n)
    span.add('free', raw, H, old, f[0], g[0])
    span.add('other_outputs', Q, D, p, q1, q2, root(f[1]), root(g[1]), root(K), root(V))
    skip = [mul(x, y) for a, x in left.items() for b, y in right.items() if (a,b) not in selected]
    span.add('other_products', *skip)
    for a, b in selected:
        span.add(a + '_' + b, mul(left[a], right[b]))
    # Same test in the other direction. There is no borrowed input from the forward pass.
    ik, iq, id0 = raw[72], j.I[Q[0]], end[72]
    J = mul(A[0], iq)
    x, y, z = mul(A[0], id0), mul(Q[1], iq), mul(Q[2], iq)
    h, l = mul(g[0], Q[1]), mul(f[0], A[1])
    bl = dict(L=f[0], M=f[1], N=g[0], P=g[1], p=p, x=x, y=y, z=z,
              ik=ik, iq=iq, id0=id0, J=J)
    br = dict(A=A, Q=Q, D=D[:2], h=h, l=l, M=root(f[1]), G=root(g),
              U=root(K), W=root(old), V=root(V), H=root(H))
    bs = (('p','W'), ('x','G'), ('y','G'), ('y','U'), ('z','G'), ('z','U'), ('z','W'))
    invspan = BinarySpan(n)
    invspan.add('free', end, H, old, iq, ik)
    invspan.add('other_outputs', A, B, f, g, h, l, p, J, x, y, z, root(Y[1]), root(T))
    sk = [mul(a, b) for r, a in bl.items() for c, b in br.items() if (r,c) not in bs]
    invspan.add('other_products', *sk)
    for a, b in bs:
        invspan.add(a + '_' + b, mul(bl[a], br[b]))
    for test, k in [(span, 28), (invspan, 31)]:
        assert test.gain('other_outputs') == k*12
        assert all(test.gain(name) == 24 for name in list(test.steps)[3:])
    assert span.steps['s_W']['rank'] == 3925 and invspan.steps['z_W']['rank'] == 5461
    return dict(backward_tensor=invspan.steps, sample_count=n, selection='first active weighted in fixture order',
                forward_tensor=span.steps, exposed=floors)


def verify_columns(ref, A, B, T, D, Q, logs, rev):
    """No reference information flows to either of the two implementations."""
    for k in ('K','V','p','Y','f','g','H'):
        eq(logs[k], rev[k])
    for block in ('piv','rows','u','w','t','rem'):
        for k, item in logs[block].items():
            eq(item, rev[block][k])
    eq(logs['f'], ref[7])
    eq(logs['g'], ref[8])
    a, b = np.ones_like(A[:1]), A[:0]
    for i, pair in enumerate(ref[:7], 1):
        next_a = j.prod(pair, a)
        if len(b):
            next_a ^= j.sh(b, 2)
        a, b = next_a, a
        eq(logs['piv'][i], pair)
        if i < 6:
            eq(logs['rows'][i], a)
    eq(a, A)
    eq(b, B)
    # Independent triangular contraction: reduce A[1:] and Q[2:] in tandem.
    r = np.stack((A[1:], Q[2:]))
    y = mul(sq(A[0]), T[:2])
    z = mul(sq(Q[0]), T[2:]) ^ mul(sq(Q[1]), T[:2])
    a, b = A, B
    for i in range(7, 0, -1):
        u, v = mul(r[:, 0], j.I[a[0]])
        eq(u, logs['u'][i])
        if i == 7:
            eq(v, logs['q2'])
        else:
            eq(v, mul(logs['f'][0], logs['w'][i]) ^ mul(logs['q1'], u))
        y ^= mul(ref[i-1], sq(u))
        z ^= mul(ref[i-1], sq(v))
        if i > 1:
            t = mul(r[:, :1], j.I[b[0]])
            r = r[:, 1:] ^ mul(t, b[1:])
            eq(r[0], logs['rem'][i-1])
            a, b = b, logs['rows'][i-2] if i > 2 else np.ones_like(A[:1])
    eq(y, logs['Y'])
    eq(z, logs['Z'])
    eq(mul(sq(ref[7,0]), y), ref[7])
    eq(mul(sq(ref[8,0]), z), ref[8])
    # Infinity expansion in z: Q=f A+z² B, D=g Q+z² A.
    eq(j.prod(A, ref[7]) ^ j.sh(B, 2), Q)
    eq(j.prod(Q, ref[8]) ^ j.sh(A, 2), D)


def check():
    sums = {k:hashlib.sha256() for k in ('input','output','control','in_packet','out_packet','Y_Z')}
    ledger = None
    tests = active = defect = 0
    cohort = {k:0 for k in j.COHORTS if k != 'all'}
    proof = None
    for pos, v, sel, A, B, T, D, Q in j.batches7(size=6144):
        assert tests == pos
        n = len(sel)
        src = np.zeros((73, n), np.int32)
        src[0] = 1
        src[1:71] = v['S']
        src[71] = sel
        ix = np.flatnonzero(sel)
        ref = src.copy()
        src[np.ix_(AI + BI + TI[:4], ix)] = np.vstack((A,B,T))
        ref[np.ix_(DI + QI, ix)] = np.vstack((D,Q))
        src[72, ix], ref[72, ix] = j.I[A[0]], j.I[D[0]]
        out, logs, fw = run(src, False)
        eq(out, ref)
        restored, rev, back = run(out, True)
        eq(restored, src)
        for name, block in (('input',src[:71]),('output',out[:71]),('control',out[71:72]),
                            ('in_packet',src[72:]),('out_packet',out[72:])):
            sums[name].update(j.canonical_bytes(block))
        if len(ix):
            if ledger is None:
                ledger = dict(forward=fw, reverse=back)
            assert ledger == dict(forward=fw, reverse=back)
            verify_columns(v['f'][:9, :, sel], A, B, T, D, Q, logs, rev)
            sums['Y_Z'].update(j.canonical_bytes(np.vstack((logs['Y'], logs['Z']))))
            if not pos:
                assert len(ix) >= SAMPLES
                proof = witnesses(src[:, ix], out[:, ix], logs, rev)
        for key in cohort:
            sl = j.COHORTS[key]
            cohort[key] += j.pop((pos+ix >= sl.start) & (pos+ix < sl.stop))
        tests += n
        active += len(ix)
        defect += j.pop(A[7] == 0)
    hashes = {k:h.hexdigest() for k,h in sums.items()}
    old = j.rec6('recent')['VERIFIED']['sites']['7']
    assert ledger['forward']['products'] == 145 and ledger['reverse']['products'] == 148
    assert ledger['forward']['inversions'] == 9 and ledger['reverse']['inversions'] == 8
    assert hashes['output'] == old['rows_E']['output_hash']
    assert hashes['control'] == old['control_sha']
    assert (tests,active,tests-active,defect) == (103078,102209,869,28)
    assert cohort == old['active_cohorts']
    return dict(samples=tests, active=active, bypass=tests-active, A7_zero=defect,
                active_by_cohort=cohort, failed_words=0, sha256=hashes, words=ledger, witness=proof)


def save(name, obj):
    path = HERE / name
    body = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
    path.write_text(body, encoding='utf-8')
    assert json.loads(path.read_text(encoding='utf-8')) == obj


def main():
    report = check()
    scope = ('7→9 și revenire, două trepte unitare cu bit furnizat. '
             'Cuvinte GF(4096), toate registrele ocupate și pachetul, fără circuit.')
    fw, bw = report['words']['forward'], report['words']['reverse']
    count = fw['products'] + bw['products']
    inverses = fw['inversions'] + bw['inversions']
    proof = report['witness']
    # The charged product for p belongs to the two-step module below.
    history = sum(fw['groups'][key] for key in ('old_rows','coordinates','remainders','three_pairs')) - 1
    assert history == 109
    core = [proof[tag + '_tensor']['other_outputs']['words'] + 2 + 6
            for tag in ('forward','backward')]
    assert core == [fw['products'] - history, bw['products'] - history] == [36, 39]
    # Subsets inherit independence because the entire list has full incremental bit rank.
    cases = dict(
        rows_and_coordinates=['destination','D1_to_D5','pivots_2_to_9','U_and_W','K_and_V','two_ratios'],
        rows_and_remainders=['destination','D1_to_D5','pivots_2_to_9','remainders_1_to_6'],
        listed_words=list(proof['exposed']['forward']['steps'])[1:])
    minima = {}
    for family, keys in cases.items():
        minima[family] = [sum(proof['exposed'][d]['steps'][k]['added'] for k in keys)//12
                          for d in ('forward','return')]
    assert list(minima.values()) == [[74,74],[76,76],[105,105]]
    # The forward inversions of Y0 and Z0 give L and N, which are already
    # among the exposed pivots. Grant these two extra words for the floor.
    # All other inversions in the program are covered by 1/k_i.
    actual = {family:[pair[0]-2, pair[1]] for family, pair in minima.items()}
    assert actual['rows_and_coordinates'] == [72,74]
    report.update(scope=scope, products_roundtrip=count, inversions_roundtrip=inverses,
                  history_M_each_excluding_p=history, joint_bilinear_exact_M=core,
                  joint_scope='Forms, selected terms and required readouts in witnesses() and REPORT.md. Field-linear combinations of products plus binary affine skips.',
                  exposure_floor_M=minima, exposure_sets=cases,
                  exposure_plus_free_forward_L_N_M=actual,
                  exposure_scope='Bits of requested intermediate words on active columns, with all 1/k_i and 1/L_i granted. Only field products may add nonlinear words.',
                  gates=None, HMR=None, phase=None, scratch=None, global_Q=None)
    missing = ['Un calcul al contribuțiilor vechi care evită familiile excluse.',
               'Costul inversărilor, al controlului și al rutării salturilor.',
               'Circuit reversibil, auxiliare, faze HMR, lățime și scor global.']
    projected = dict(build=False, net_saving=None, target_exclusive_T=LIMIT,
                     assumption='42 T/M doar pentru produsele variabile, fără tariful inversărilor și al rutării.',
                     prototype_products_only_T=count*42,
                     exposure_floors_products_only_T={k:42*sum(v) for k,v in minima.items()},
                     exposure_with_L_N_granted_T={k:42*sum(v) for k,v in actual.items()},
                     max_roundtrip_M_at_rate=(LIMIT-1)//42,
                     remaining_M_if_bilinear_module_separate=(LIMIT-1)//42-sum(core),
                     physical_T=None, global_Q=None, gates=None, HMR=None, score=None)
    verified = {k:report[k] for k in ('samples','active','bypass','A7_zero','failed_words','words',
                                      'joint_bilinear_exact_M','exposure_floor_M','exposure_plus_free_forward_L_N_M')}
    verified.update(output_sha256=report['sha256']['output'], rank_cases=SAMPLES,
                    gates=None, HMR=None, global_Q=None)
    handoff = dict(track='astra_fuse', scope=scope, verified=verified, projected=projected,
                   missing=missing, build=False, net_saving=None)
    save('receipt.json', dict(VERIFIED=report, PROJECTED=projected))
    save('handoff.json', handoff)
    print('VERIFIED', report['samples'], report['active'], 'M', fw['products'], bw['products'],
          'inversions', fw['inversions'], bw['inversions'], 'bilinear', core,
          'exposed floors', minima, flush=True)
    print('PROJECTED', projected['prototype_products_only_T'], 'products only, build false', flush=True)


if __name__ == '__main__':
    main()
