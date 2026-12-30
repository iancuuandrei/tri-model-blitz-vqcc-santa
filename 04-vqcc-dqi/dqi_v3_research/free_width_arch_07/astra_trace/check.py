# SPDX-License-Identifier: Apache-2.0
"""Direct adjoint and trace projections at 7 -> 9. Algebra only."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import seven as j
import hashlib
import json
from itertools import combinations
from functools import lru_cache

np, M, S, I = j.np, j.mul, j.sq, j.I
here = Path(__file__).resolve().parent
xor = np.bitwise_xor.reduce


class Count:
    """One M per GF(4096) product. Public linear maps outside the counter."""
    def __init__(self):
        self.m = self.i = 0

    def mul(self, a, b):
        p = M(a, b)
        self.m += p.size // p.shape[-1]
        return p

    def inv(self, a):
        assert a.ndim == 1 and a.all()
        self.i += 1
        return I[a]

    def read(self):
        return dict(M=self.m, I=self.i)


def linear(matrix, vectors):
    return xor(M(matrix[:, :, None], vectors[None, :, :]), axis=1)


@lru_cache(None)
def basis(n):
    x = np.arange(n, dtype=np.int32)
    v = np.ones((n, n), dtype=np.int32)
    for k in range(1, n):
        v[:, k] = M(v[:, k-1], x)
    a = np.hstack((v, np.eye(n, dtype=np.int32)))
    for k in range(n):
        assert a[k, k]
        a[k] = M(a[k], I[a[k, k]])
        col = a[:, k].copy()
        col[k] = 0
        a ^= M(col[:, None], a[k])
    j.eq(linear(a[:, n:], v), np.eye(n, dtype=np.int32))
    return v, a[:, n:]


def conv(l, r, count, known=None):
    """Polynomial interpolation, optionally supplying the product at zero."""
    v, w = basis(len(l) + len(r) - 1)
    x, y = linear(v[:, :len(l)], l), linear(v[:, :len(r)], r)
    if known is None:
        z = count.mul(x, y)
    else:
        z = np.vstack((known, count.mul(x[1:], y[1:])))
    return linear(w, z)


def shift(v, m, prod=M):
    """Multiplication by y modulo y^7 + sum_i m_i y^i. Ascending in y."""
    u = prod(m, v[6])
    u[1:] ^= v[:6]
    return u


def reduce13(p, m, prod=M):
    r = p.copy()
    for i in range(5, -1, -1):
        r[i:i+7] ^= prod(m, r[i+7])
    return r[:7]


def square_mod(x, m, prod=M):
    p = j.blank(13, x.shape[-1])
    p[::2] = S(x)
    return reduce13(p, m, prod)


def high_solution(cols, rhs, cnt):
    """Solve L_b U = y^14 mod a. Only the four highest coefficients of U."""
    h = np.concatenate((cols, rhs[:, None, :]), axis=1)[::-1].copy()
    bad_pivot = np.zeros(h.shape[-1], dtype=bool)
    inv = []
    for k in range(7):
        # Unit steps imply all leading minors are nonzero (see REPORT).
        bad_pivot |= h[k, k] == 0
        beta = cnt.inv(h[k, k])
        inv.append(beta)
        h[k, k+1:] = cnt.mul(h[k, k+1:], beta)
        if k < 6:
            h[k+1:, k+1:] ^= cnt.mul(h[k+1:, k:k+1], h[k, k+1:])
    for k in range(5, 2, -1):
        h[k, 7] ^= xor(cnt.mul(h[k, k+1:7], h[k+1:, 7]), axis=0)
    return h[6:2:-1, 7], np.stack(inv), bad_pivot


def adjoint(a, b, pa):
    """No old moments, numerator or Euclidean history. All valid a,b."""
    cnt = Count()
    m = cnt.mul(a[:0:-1], pa)
    cols = [b[::-1]]
    for _ in range(6):
        cols.append(shift(cols[-1], m, cnt.mul))
    cols = np.stack(cols, axis=1)
    rhs = square_mod(m, m, cnt.mul)
    assert cnt.read() == dict(M=91, I=0)
    upper, inv, zero_pivots = high_solution(cols, rhs, cnt)
    assert cnt.read() == dict(M=237, I=7)
    delta = j.blank(4, len(pa))
    for k in range(4):
        delta[k] = cnt.mul(upper[k], pa)
        if k:
            delta[k] ^= xor(cnt.mul(m[7-k:], delta[:k]), axis=0)
    assert cnt.read() == dict(M=247, I=7)
    return delta, dict(m=m, cols=cols, rhs=rhs, inv=inv, upper=upper, zero_pivots=zero_pivots)


def ratio2(a, b, pa, prod):
    x = prod(b[0], pa)
    return np.stack((x, prod(b[1] ^ prod(a[1], x), pa)))


def fpivot(d, q, seed, cnt):
    t = cnt.inv(seed[0])
    f = np.stack((t, cnt.mul(seed[1], S(t))))
    y = conv(f, d, cnt)
    y[2:] ^= q
    return y, f


def forward(a, b, t, pa, project=adjoint):
    delta, info = project(a, b, pa)
    x = t ^ delta
    cnt = Count()
    y = cnt.mul(S(a[0]), x[:2])
    q, f = fpivot(a, b, y, cnt)
    # Q E' = (Q^2 X + Q/A)/z^2. The two new seed words see only B/A.
    h = cnt.mul(S(q[0]), x[2:]) ^ cnt.mul(S(q[1]), x[:2])
    h ^= ratio2(a, b, pa, cnt.mul)
    d, g = fpivot(q, a, h, cnt)
    pd = cnt.mul(cnt.mul(y[0], h[0]), pa)
    assert cnt.read() == dict(M=32, I=2)
    return d, q, pd, dict(info=info, x=x, f=f, g=g, seed=y, seed2=h)


def rpivot(y, d, py, cnt):
    pd = cnt.inv(d[0])
    f0 = cnt.mul(y[0], pd)
    known = cnt.mul(f0, d[1])
    f = np.stack((f0, cnt.mul(y[1] ^ known, pd)))
    q = y[2:] ^ conv(f, d[1:], cnt, known)[1:]
    eta = cnt.mul(d[0], py)
    seed = np.stack((eta, cnt.mul(f[1], S(eta))))
    return q, seed, pd


def reverse(d, q, pd, project=adjoint):
    """Only real output words. No flags/arrays carried from forward."""
    cnt = Count()
    a, h, pq = rpivot(d, q, pd, cnt)
    b, y, pa = rpivot(q, a, pq, cnt)
    lo = cnt.mul(y, S(pa))
    hi = cnt.mul(S(pq), h ^ ratio2(a, b, pa, cnt.mul) ^ cnt.mul(S(q[1]), lo))
    assert cnt.read() == dict(M=34, I=2)
    delta, _ = project(a, b, pa)
    return a, b, delta ^ np.vstack((lo, hi)), pa


def frobenius(m):
    """Degree seven is prime. F^7(y)=y, F(y)!=y iff the modulus is irreducible."""
    y = j.blank(7, m.shape[-1])
    y[1] = 1
    v = y
    for _ in range(12):
        v = square_mod(v, m)
    one = j.blank(7, m.shape[-1])
    one[0] = 1
    p2 = square_mod(v, m)
    p3 = reduce13(j.prod(p2, v), m)
    p4 = square_mod(p2, m)
    p5 = reduce13(j.prod(p4, v), m)
    p6 = square_mod(p3, m)
    f = np.stack([one, v, p2, p3, p4, p5, p6], axis=1)
    u = v
    for _ in range(6):
        u = xor(M(f, u[None, :, :]), axis=1)
    good = np.all(u == y, axis=0) & np.any(v != y, axis=0)
    return good, f


def trace_fixed(a, b, pa, step=2):
    """Word count ONLY when a and every a-dependent linear map are public.
    Classification and maps here are actually computed from the operand.
    """
    m = M(a[:0:-1], pa)
    good, f = frobenius(m)
    assert good.all()
    cnt = Count()

    def conj(x, r=1):
        for _ in range(r):
            x = xor(M(f, x[None, :, :]), axis=1)
        return x

    def kmul(x, y):
        return reduce13(conv(x, y, cnt), m)

    z = b[::-1]
    bp = conj(z)
    u = kmul(bp, conj(bp))
    v = kmul(u, conj(u, step))
    if step == 2:
        w = kmul(u, conj(v, 2))
    else:
        assert step == 4
        w = kmul(conj(u, 2), v)
    # Constant term of b*w, with multiplication by y a public linear map.
    co = [z[0]]
    r = z
    for _ in range(6):
        r = shift(r, m)
        co.append(r[0])
    n = xor(cnt.mul(np.stack(co), w), axis=0)
    j.eq(reduce13(j.prod(z, w), m), np.vstack((n, j.blank(6, len(n)))))
    r = w
    for _ in range(14):
        r = shift(r, m)
    out = []
    for k in range(4):
        out.append(M(pa, r[6]))
        if k != 3:
            r = shift(r, m)
    delta = cnt.mul(np.stack(out), cnt.inv(n))
    assert cnt.read() == dict(M=50, I=1)
    return delta, n


def combinatorics():
    """The graph and support calculations used in the two product bounds."""
    def edge(i, j):
        assert (i-j) % 7
        return tuple(sorted((i % 7, j % 7)))

    def plucker(i, j, k, l):
        return [(edge(i, j), edge(k, l)), (edge(i, k), edge(j, l)),
                (edge(i, l), edge(j, k))]

    miss = [edge(i, i+1) for i in range(7)]
    poles = [edge(i+3, i+5) for i in range(7)]
    assert len(set(miss + poles)) == 14
    for i in range(7):
        a = plucker(i, i+1, i+3, i+5)
        b = plucker(i, i+1, i+2, i+4)
        assert a[0] == (miss[i], poles[i])
        assert all(t not in miss for pair in a[1:] for t in pair)
        assert b[0] == (miss[i], poles[i-1])
        assert b[2][1] == miss[(i+1) % 7]
        assert all(t not in miss for t in [*b[1], b[2][0]])
    # Track all collisions of u_i v_j = u_i u_j u_(j+1).
    groups = {}
    for i in range(7):
        for k in range(7):
            key = tuple(sorted((i, k, (k+1) % 7)))
            groups.setdefault(key, []).append((i-k) % 7)
    coll = [sorted(v) for v in groups.values() if len(v) > 1]
    assert len(groups) == 42 and coll == [[2, 6]] * 7
    counts = {2: 0, 4: 0, 6: 0}
    for stride in range(1, 7):
        starts = [i for i in range(7) if i and (i+stride) % 7]
        packings = [s for s in combinations(starts, 3)
                    if set(s) | {(i+stride) % 7 for i in s} == set(range(1, 7))]
        assert len(packings) == 1
        for lo, hi in combinations(packings[0], 2):
            c, = set(packings[0]) - {lo, hi}
            k = (c-lo)*pow((hi-lo) % 7, -1, 7) % 7
            counts[k] += 1
            bands = {2, 6, k}
            # Possible nonzero bands form a short arithmetic progression.
            assert bands == {(2+i*(4 if k != 4 else 2)) % 7
                             for i in range(len(bands))}
    assert counts[4] == 6 and sum(counts.values()) == 18
    return dict(plucker_identities_checked=14, distinct_cubic_monomials=len(groups),
                double_monomials=len(coll), possible_cyclic_bands=[[2, 6], [2, 4, 6]],
                cyclic_packings=18, adjacent=12, separated=6,
                quadratic_lower_M=10, single_component_matrix_rank_lower=[6, 5],
                projected_last_lower_M=[9, 8], projected_chain_lower_M=[29, 28],
                full_last_lower_M=[12, 11], norm_lower_M=7, four_scales_lower_M=4,
                full_chain_with_normalization_lower_M=[43, 42])


class BinarySpan:
    def __init__(self):
        self.pivots = {}

    def add(self, *arrays):
        for x in arrays:
            for y in x.reshape(-1, x.shape[-1]):
                assert (y >= 0).all() and (y < 4096).all()
                for i in range(12):
                    word = int.from_bytes(np.packbits((y >> i) & 1, bitorder='little'), 'little')
                    while word:
                        k = word.bit_length()
                        if k not in self.pivots:
                            self.pivots[k] = word
                            break
                        word ^= self.pivots[k]
        return len(self.pivots)


def signal_ranks(a, b, t, suffix, d, q, fw, indices):
    """Fixed pivot choices. Grant all inverse results used in either direction."""
    alg = fw['info']
    take = np.flatnonzero(~alg['zero_pivots'])[:3072]
    assert len(take) == 3072
    def cut(*xs):
        return np.vstack([x.reshape(-1, x.shape[-1])[:, take] for x in xs])
    start = cut(a, b, t, suffix, I[a[0]])
    final = cut(d, q, suffix, I[d[0]])
    assert len(start) == len(final) == 72
    free = cut(alg['inv'], I[a[0]], I[q[0]], I[d[0]], fw['f'][0], fw['g'][0])
    mat = cut(alg['cols'][:, 1:, :])
    normalized = cut(alg['m'])
    right = cut(alg['rhs'])
    special = cut(alg['upper'], fw['x'])
    one = np.ones_like(start[0])
    audit = {}
    for name, old, new in [('forward', start, final), ('reverse', final, start)]:
        acc = BinarySpan()
        base = acc.add(one, old)
        grant = acc.add(free)
        c = acc.add(mat)
        m = acc.add(normalized)
        r = acc.add(right)
        end = acc.add(new)
        more = acc.add(special)
        audit[name] = dict(input=base, free_inverse_union=grant, with_cols=c,
                           with_monic=m, with_rhs=r, with_endpoints=end, with_high_and_X=more,
                           lower_M=(end-grant+11)//12)
    # Alternative symmetric Bezout presentation, with no row histories.
    aa = a[:, take]
    bb = np.vstack((np.zeros_like(aa[0]), b[:, take]))
    edges = np.stack([M(aa[i], bb[k]) ^ M(aa[k], bb[i])
                      for i, k in combinations(range(8), 2)])
    z = BinarySpan()
    g = z.add(one, start, free)
    e = z.add(edges)
    assert e - g == 28*12
    audit['bezout'] = dict(base=g, with_minors=e, lower_M=(e-g)//12)
    audit.update(samples=len(take), indices_sha=j.sha(indices[take].astype('<u4')),
                 signal_sha=j.sha(np.vstack((start, final, free, mat, normalized, right, special)).astype('<u2')))
    return audit


def slots():
    # Physical words from rows35.wire_layout, including the initial constant.
    d, q, t = [0], [], list(range(1, 71))
    for k in range(10):
        if k == 7:
            src = d + q + t[:4]
        if k == 9:
            dst = d + q
        d, q, t = t[:2]+q, d, t[2:]
    assert sorted(src) == sorted(dst) == list(range(19))
    return src, dst


def run():
    src, dst = slots()
    tags = ('input', 'output', 'control', 'delta', 'E', 'frob7', 'irreducible_norm')
    hashes = {k: hashlib.sha256() for k in tags}
    def add_hash(name, data):
        hashes[name].update(j.canonical_bytes(data))
    hist = np.zeros((3, 5), np.int64)
    seen = 0
    rank = witness = None
    for pos, ref, sel, a, b, t, d_ref, q_ref in j.batches7():
        assert seen == pos
        n = len(sel)
        s = ref['S']
        phys = np.vstack((np.ones_like(s[:1]), s))
        orig = phys.copy()
        flag = sel.astype(np.uint16)
        inds = np.arange(pos, pos+n)
        cohorts = (inds >= 102400).astype(int) + (inds >= 102414).astype(int)
        seen += n
        for k in range(3):
            hist[k, 0] += j.pop(cohorts == k)
        packet = np.zeros(n, dtype=np.int32)
        packet[sel] = I[a[0]]
        orig[np.ix_(src, sel)] = np.vstack((a, b, t))
        add_hash('input', orig)
        add_hash('control', flag)
        dest = orig.copy()
        pout = packet.copy()
        if sel.any():
            d, q, pd, fw = forward(a, b, t, packet[sel])
            j.eq(d, d_ref)
            j.eq(q, q_ref)
            j.eq(pd, I[d_ref[0]])
            dest[np.ix_(dst, sel)] = np.vstack((d, q))
            pout[sel] = pd
            old = dest[np.ix_(dst, sel)]
            ra, rb, rt, rp = reverse(old[:10], old[10:], pout[sel])
            j.eq(ra, a); j.eq(rb, b); j.eq(rt, t); j.eq(rp, packet[sel])
            # The old moments and the f tape are checker inputs only.
            x, _, e = j.head6(s[:, sel], 7, a, b)
            j.eq(fw['x'], x)
            j.eq(j.prod(a, fw['x'])[:4], e)
            j.eq(fw['f'], ref['f'][7][:, sel])
            j.eq(fw['g'], ref['f'][8][:, sel])
            # Alternative E interface only. Do not charge it to the X route.
            ec = Count()
            j.eq(conv(a[:4], t, ec)[:4] ^ fw['info']['upper'], e)
            assert ec.read() == dict(M=7, I=0)
            add_hash('delta', x ^ t)
            add_hash('E', e)
            alg = fw['info']
            ir, _ = frobenius(alg['m'])
            add_hash('frob7', ir)
            ix = inds[sel]
            for k in range(3):
                co = cohorts[sel] == k
                hist[k, 1:] += [j.pop(co), j.pop(co & (a[-1] == 0)),
                                j.pop(co & ir), j.pop(co & alg['zero_pivots'])]
            if ir.any():
                ai, bi, ti = a[:, ir], b[:, ir], t[:, ir]
                if witness is None:
                    witness = dict(index=int(ix[ir][0]), A=ai[:, 0].tolist(),
                                   B=bi[:, 0].tolist(), delta=(x[:, ir] ^ ti)[:, 0].tolist())
                di, qi, pi, z = forward(ai, bi, ti, I[ai[0]], trace_fixed)
                j.eq(di, d[:, ir]); j.eq(qi, q[:, ir]); j.eq(pi, pd[ir])
                j.eq(z['x'], x[:, ir])
                aa, bb, tt, pp = reverse(di, qi, pi, trace_fixed)
                j.eq(aa, ai); j.eq(bb, bi); j.eq(tt, ti); j.eq(pp, I[ai[0]])
                other, norm = trace_fixed(ai, bi, I[ai[0]], 4)
                j.eq(other, ti ^ x[:, ir])
                j.eq(norm, z['info'])
                add_hash('irreducible_norm', norm)
            if rank is None:
                assert ix[-1] < 102400
                rank = signal_ranks(a, b, t, s[18:, sel], d, q, fw, ix)
        add_hash('output', dest)
        ret = dest.copy()
        pin = pout.copy()
        if sel.any():
            ret[np.ix_(src, sel)] = np.vstack((ra, rb, rt))
            pin[sel] = rp
        j.eq(ret, orig); j.eq(pin, packet)
        j.eq(dest[:, ~sel], phys[:, ~sel]); j.eq(pout[~sel], packet[~sel])
        j.eq(dest[19:], phys[19:])
    n, active, defect, irr, zero_pivots = map(int, hist.sum(axis=0))
    assert (seen, n, active, defect) == (103078, 103078, 102209, 28)
    assert 0 < irr < active
    sha = {k: value.hexdigest() for k, value in hashes.items()}
    old = j.rec6('recent')['VERIFIED']['sites']['7']
    assert sha['output'] == old['rows_E']['output_hash']
    assert sha['control'] == old['control_sha']
    tests = dict(rows=n, active=active, bypass=n-active, A7_zero=defect,
                 irreducible=irr, cases_with_zero_pivot=zero_pivots,
                 cohort_order=['weighted', 'historical', 'directed'],
                 columns=['rows', 'active', 'A7_zero', 'irreducible', 'cases_with_zero_pivot'],
                 cohorts=hist.tolist(), mismatches=0,
                 checks=['delta, X, E', 'f8, f9, Q, D', 'both reciprocal packets',
                         'reverse using only D,Q,packet', 'occupied bypass and suffix',
                         'two conjugate packings on irreducible lanes'],
                 sha256=sha, first_irreducible=witness)
    return tests, rank


def main():
    proof = combinatorics()
    tests, ranks = run()
    full = ranks['forward']['lower_M'] + ranks['reverse']['lower_M']
    assert full * 42 >= 6120
    scope = ('7→9 regulat, c furnizat, pe cuvinte. Rezolvarea în algebra cât pe toate '
             'intrările. Urma și limita pe blocuri sunt pentru gradul 7 ireductibil.')
    costs = dict(feedback_forward=dict(M=32, I=2), feedback_reverse=dict(M=34, I=2),
                 adjoint_delta_each=dict(M=247, I=7), adjoint_to_E_instead=dict(M=244, I=7),
                 adjoint_forward=dict(M=279, I=9), adjoint_reverse=dict(M=281, I=9),
                 trace_public_A_delta_each=dict(M=50, I=1))
    v = dict(track='astra_trace', scope=scope, checks=tests, counted_words=costs,
             rank_witness=ranks, trace_support=proof,
             cost_model='Field products and scalar inversions only. No row exchanges on unit paths. The 50 M count grants all A-dependent linear maps, including Frobenius.',
             rank_scope='First 3072 active weighted cases without zero pivots. Free all scalar inverse outputs from either program and both packets. Require normalized modulus, multiplication matrix, y^14 mod a and I/O.',
             modular_scope='F_q-linear layers on all of K, two conjugate doublings and a projected bilinear layer. No charges for norm, scale or A-dependent linear maps in the 28-29 lower bounds.',
             gate_T=None, HMR=None, Q=None, global_Q=None)
    missing = ['Circuit pe biți, lățime, semne HMR și curățare.',
               'Tariful aplicațiilor liniare dependente de A, al clasificării, controlului și salturilor.',
               'O proiecție care evită atât sistemul explicit cât și blocurile de conjugate analizate.']
    fixed = 1890 + 1914
    p = dict(build=False, net_saving=None, gate_T=None, HMR=None, Q=None, global_Q=None,
             new_score=None, target_exclusive_T=6120,
             conditional_only=dict(T_per_M=42, retained_E_rows_T=fixed,
                 symmetric_projection_cap_M=(6120-fixed-1)//84,
                 E_rows_plus_projected_chain_min_T=[fixed+84*k for k in proof['projected_chain_lower_M']],
                 E_rows_plus_Bezout_min_T=fixed+84*ranks['bezout']['lower_M'],
                 full_matrix_ports_min_T=42*full,
                 feedback_plus_full_norm_chain_M=[66+2*k for k in proof['full_chain_with_normalization_lower_M']],
                 feedback_plus_full_norm_chain_T=[42*(66+2*k) for k in proof['full_chain_with_normalization_lower_M']]),
             missing=missing)
    h = dict(track='astra_trace', scope=scope,
             verified=dict(rows=tests['rows'], active=tests['active'], bypass=tests['bypass'],
                           A7_zero=tests['A7_zero'], irreducible=tests['irreducible'],
                           mismatches=0, counted_words=costs, output_sha=tests['sha256']['output'],
                           fused_matrix_lower_M_both=full, trace_projected_lower_M_each=[29, 28],
                           gate_T=None, HMR=None, Q=None, global_Q=None),
             projected=p, missing=missing, build=False, net_saving=None)
    for name, obj in [('receipt.json', dict(VERIFIED=v, PROJECTED=p)), ('handoff.json', h)]:
        (here/name).write_text(json.dumps(obj, indent=2, ensure_ascii=False,
                                         allow_nan=False)+'\n', encoding='utf-8')
    print('VERIFIED', tests, ranks, proof, flush=True)
    print('PROJECTED', p['conditional_only'], flush=True)


if __name__ == '__main__':
    main()
