# SPDX-License-Identifier: Apache-2.0
r"""Fixed public Google VQCC DQI, S3 on the padded pair. CPU only.
Run with the prescribed prefix and python -I -B ..\guard.py check.py.
Independent word algorithm. No S3 gate or space claim.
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
sys.path.insert(0, str(LAB / 'free_width_arch_11' / 'chair'))
import fold as j                       # authorized arithmetic / read-only R09 maps

M, sq, inv, root = j.mul, j.sq, j.I, j.ref.sqrt_table
Z = np.int32
DELTA = 2048
KAPPA = int(root[DELTA])
assert int(sq(np.array([KAPPA], Z))[0]) == DELTA
N = 17


def zeros(*shape):
    return np.zeros(shape, Z)


def eq(x, y):
    if not np.array_equal(x, y):
        raise AssertionError((np.shape(x), np.shape(y), np.argwhere(x != y)[:3].tolist()))


def groups(x):
    for k in np.unique(x):
        yield int(k), np.flatnonzero(x == k)


def lin(mat, x):
    # All coefficients are public. Keep intermediate buffers small.
    out = zeros(len(mat), *x.shape[1:])
    for i, row in enumerate(mat):
        u = np.flatnonzero(row == 1)
        if len(u):
            out[i] = np.bitwise_xor.reduce(x[u], axis=0)
        v = np.flatnonzero(row > 1)
        if len(v):
            out[i] ^= np.bitwise_xor.reduce(M(row[v].reshape((-1,)+(1,)*(x.ndim-1)), x[v]), axis=0)
    return out


def eye(n):
    return np.eye(n, dtype=Z)


def invert(mat):
    n = len(mat)
    z = np.hstack((mat, eye(n)))
    for i in range(n):
        pos = i + np.flatnonzero(z[i:, i])[0]
        z[[i, pos]] = z[[pos, i]]
        z[i] = M(z[i], inv[z[i, i]])
        c = z[:, i].copy()
        c[i] = 0
        z ^= M(c[:, None], z[i])
    eq(z[:, :n], eye(n))
    return z[:, n:]


def conv(x, y):
    if len(x) < len(y):
        x, y = y, x
    z = zeros(len(x)+len(y)-1, x.shape[-1])
    for i, v in enumerate(y):
        z[i:i+len(x)] ^= M(v, x)
    return z


def qmul(x):
    y = zeros(len(x)+2, x.shape[-1])
    y[2:] = x
    y[1:-1] ^= x
    y[:-2] ^= M(DELTA, x)
    return y


def qpow(n):
    z = np.ones((1, 1), Z)
    for _ in range(n):
        z = qmul(z)
    return z[:, 0]


def qr(x):
    z = x.copy()
    for i in range(len(x)-1, 1, -1):
        z[i-1] ^= z[i]
        z[i-2] ^= M(DELTA, z[i])
    return z


def grid(x):
    y = x.copy()
    for i in range(0, len(x)-2, 2):
        y[i:] = qr(y[i:])
    return y


@cache
def chart(n, w):
    # R14's conjugate parameter t. q=t/(1+t)^2, X=theta+t/(1+t).
    # Compose with the public monomial -> q-grid map. The negative weight
    # on the inverse is essential, including at the final, odd precision.
    a = zeros(2*n, 2*n)
    for k in range(n):
        power = w - 2*k
        for r in range(n-k):
            i = 2*(k+r)
            if (r & power) == r:
                a[i, 2*k] = a[i+1, 2*k+1] = 1
            if r and ((r-1) & (power-1)) == r-1:
                a[i, 2*k+1] = 1
    return lin(a, grid(eye(2*n)))


@cache
def charts():
    return chart(N, 18)[:, :19], invert(chart(N, -18))


def kmul(x, y):
    a, b = x[..., 0, :], x[..., 1, :]
    c, d = y[..., 0, :], y[..., 1, :]
    ac = M(a, c)
    return np.stack((ac ^ M(DELTA, M(b, d)), ac ^ M(a ^ b, c ^ d)), axis=-2)


def ksqr(x):
    t = sq(x[..., 1, :])
    return np.stack((sq(x[..., 0, :]) ^ M(DELTA, t), t), axis=-2)


def kinv(x):
    a, b = x
    norm = sq(a) ^ M(a, b) ^ M(DELTA, sq(b))
    assert norm.all()
    return M(np.stack((a ^ b, b)), inv[norm])


@cache
def vand(n):
    out = np.ones((n, n), Z)
    points = np.arange(n, dtype=Z)
    for i in range(1, n):
        out[:, i] = M(points, out[:, i-1])
    return out, invert(out)


@cache
def middle_plan(n, low, count):
    # Output (a*b)[low:low+count], len(a)=len(b)=n and low+count=n.
    # This is the adjoint of multiplying n and count coefficients.
    assert low+count == n
    r = n + count - 1
    v, vi = vand(r)
    x, y, z = v[:, :n], vi.T[:, :n], v[:, :count].T
    # b has to be read as b[n-1-i] at i in [0,n); the remaining
    # coordinates are zero. Reverse the output window as well.
    x, y, z = x.copy(), y[:, ::-1].copy(), z[::-1].copy()
    for i in range(n):
        expected = zeros(count, n)
        for k in range(count):
            if low+k >= i:
                expected[k, low+k-i] = 1
        eq(lin(z, M(x[:, i:i+1], y)), expected)
    return x, y, z


PREC = (1, 2, 3, 5, 9, 17)


def reciprocal(c, audit=False):
    # One unit, 17 coefficients. u=c*u^2 in local coordinates.
    # The lift of [h,k) only needs u[:h]. Even and odd middle products
    # are evaluated on base-field points, in both extension coordinates.
    n = c.shape[-1]
    forward, backward = charts()
    v = lin(forward, c).reshape(17, 2, n)
    assert not v[19:].any() and v[0].any(0).all()
    u = zeros(17, 2, n)
    u[0] = kinv(v[0])
    products = 0
    for h, top in zip(PREC, PREC[1:]):
        s = ksqr(u[:h])
        for parity in (0, 1):
            first = (h + 1 - parity)//2
            seq = v[parity:top:2]
            length = len(seq)
            count = length-first
            if not count:
                continue
            assert length <= h
            a, b, d = middle_plan(length, first, count)
            u[2*first+parity:top:2] = lin(d, kmul(lin(a, seq), lin(b, s[:length])))
            products += len(a)
    assert products == 42, products
    if audit:
        w = zeros(17, 2, n)
        for i in range(17):
            w[i:] ^= kmul(v[i], u[:17-i])
        w[0, 0] ^= 1
        assert not w.any()
    return lin(backward, u.reshape(34, n))


@cache
def moments_map(k):
    # L(X^i) = [X^33](X^i mod q^17). Its sequence satisfies q^17.
    q = qpow(17)
    seq = zeros(35+k-1)
    seq[33] = 1
    for i in range(34, len(seq)):
        seq[i] = np.bitwise_xor.reduce(M(seq[i-34:i], q[:34]))
    return seq[np.add.outer(np.arange(35), np.arange(k))]


def moments(a, b):
    # Equivalent to 51 evaluations of the ordinary product, then a
    # public projection. Batch simulation uses the direct product.
    x = conv(a, b)
    return lin(moments_map(len(x)), x)


def step_cost(n, h, prev, final):
    # Counts of variable base-field products for the literal recurrence.
    # Leading monic terms enter by XOR. No constant maps or masks priced.
    if final:
        return n*h + 1 + n
    return 3*n*h + h*(h+1)//2 + (prev+1 if n else 0)


def last_column(t, size, b):
    """Solve T_d r = e_(d-1)/b. No oracle degrees or block lengths.

    At normal index n, P is monic and orthogonal to X^0 ... X^(n-1).
    ell_i=<P,X^i P> uses only squares of P, for the Hankel functional t.
    h is the first nonzero ell_(h-1), so P/H is the LAST column of
    the inverse of the next (n+h)-square leading section.
    """
    lanes = len(size)
    P = zeros(18, lanes)
    P[0] = 1
    prev = zeros(18, lanes)
    old = zeros(lanes)
    oldinv = zeros(lanes)
    index = zeros(lanes)
    r = zeros(18, lanes)
    jumps = zeros(lanes)
    bad = np.zeros(lanes, np.uint32)
    cost = zeros(lanes)
    blocks = zeros(lanes)
    events = Counter()
    for n in range(18):
        ix = np.flatnonzero(index == n)
        if not len(ix):
            continue
        assert (n < size[ix]).all() and np.all(P[n, ix] == 1)
        ps = sq(P[:n, ix])
        def ell(i, where):
            col = ix[where]
            v = t[2*n+i, col].copy()
            if n:
                v ^= np.bitwise_xor.reduce(M(ps[:, where], t[i:2*n+i:2, col]), axis=0)
            return v
        h = np.ones(len(ix), Z)
        live = np.arange(len(ix))
        H = zeros(len(ix))
        k = 0
        while len(live):
            assert (n+k < size[ix[live]]).all()
            e = ell(k, live)
            H[live] = e
            live = live[e == 0]
            h[live] += 1
            k += 1
        assert H.all()
        for w, take in groups(h):
            ids = ix[take]
            blocks[ids] += 1
            jumps[ids] = np.maximum(jumps[ids], w)
            events[(n, w)] += len(ids)
            if w > 1:
                bad[ids] |= np.uint32(((1 << (w-1))-1) << n)
            final = n+w == size[ids]
            loc = take[final]
            if len(loc):
                tar = ix[loc]
                z = inv[M(H[loc], b[tar])]
                r[:n, tar] = M(P[:n, tar], z)
                r[n, tar] = z
                cost[tar] += step_cost(n, w, 0, True)
                index[tar] = 19
            loc = take[~final]
            if not len(loc):
                continue
            tar = ix[loc]
            val = H[loc]
            iv = inv[val]
            # q_i polynomials are a monic X^w plus w lower terms.
            more = [ell(w+i, loc) for i in range(w)]
            a = []
            for i in range(w):
                v = more[i].copy()
                for z in range(i):
                    v ^= M(a[z], more[i-z-1])
                a.append(M(iv, v))
            p = P[:n+1, tar]
            nxt = zeros(n+w+1, len(tar))
            nxt[w:] = p
            for i, alpha in enumerate(reversed(a)):
                nxt[n+i] ^= alpha
                if n:
                    nxt[i:i+n] ^= M(p[:-1], alpha)
            if n:
                beta = M(val, oldinv[tar])
                for deg, g in groups(old[tar]):
                    assert deg < n
                    nxt[deg, g] ^= beta[g]
                    if deg:
                        nxt[:deg, g] ^= M(prev[:deg, tar[g]], beta[g])
                prev[:n+1, tar] = p
            else:
                prev[0, tar] = 1
            cost[tar] += step_cost(n, w, old[tar], False)
            P[:n+w+1, tar] = nxt
            old[tar] = n
            oldinv[tar] = iv
            index[tar] = n+w
    assert (index == 19).all() and r.any(axis=0).all()
    return r, dict(max_block=jumps, gaps=bad, blocks=blocks, cost=cost, events=events)


def compose(a, b):
    # The 19th coefficient is a reference to b[17], not a new input.
    c = zeros(19, len(b[0]))
    c[:18] = a ^ M(KAPPA, b)
    c[1:] ^= b
    return c


def pair_map(sigma, w, s):
    # sigma_j=L(X^j r/C). For k>=0 the target Hankel entries are
    # sigma_(s+k), where indices in the true system start at zero.
    # Mask the free prefix only at output. Both RHSs have zero prefix.
    L = zeros(34, len(s))
    for k, ids in groups(s):
        assert not w[:k, ids].any() and not w[17:17+k, ids].any()
        n = 17-k
        if n:
            t = sigma[k:k+2*n-1, ids]
            for i, j0 in ((0, 17), (17, 0)):
                # Transposed multiplication with rank 2*n-1.
                y = w[i+k:i+17, ids]
                x = zeros(n, len(ids))
                for u in range(n):
                    x ^= M(t[u:u+n], y[u])
                L[j0+k:j0+17, ids] = x
    return L


def certificate(c, b, gam, t, r, s):
    # Independent equation, without any moment / congruence identities.
    q = qpow(17)
    prod = conv(c, gam)
    prod[0] ^= 1
    assert not grid(prod)[:34].any()
    for k, ids in groups(s):
        d = 18-k
        assert not r[d:, ids].any() and not c[:k, ids].any() and not b[:k, ids].any()
        test = zeros(35, len(ids))
        test[:] = q[:, None]
        u = conv(b[k:, ids], r[:d, ids])
        test[:len(u)] ^= u
        assert not j.rem(test, c[k:, ids]).any()
        for i in range(d):
            v = np.bitwise_xor.reduce(M(r[:d, ids], t[i:i+d, ids]), axis=0)
            if i == d-1:
                eq(v, inv[b[17, ids]])
            else:
                assert not v.any()


def solve(a, b, w, audit=True):
    # S3 takes only its external port, not degree or any reference data.
    c = compose(a, b)
    assert c[18].all()
    s = np.minimum(j.first(c), j.first(b))
    assert np.all(s <= 17)
    gamma = reciprocal(c, audit)
    t = moments(gamma, b)
    t[34] ^= 1                   # the infinity term, NOT optional
    r, stats = last_column(t, 18-s, c[18])
    if audit:
        certificate(c, b, gamma, t, r, s)
    sigma = moments(gamma, r)
    out = pair_map(sigma, w, s)
    stats.update(s=s, first_moment=t[0], B_bad=~qr(b)[:2].any(0),
                 C0=qr(c)[:2], T_last=t[34], r=r, sigma=sigma)
    return out, stats


def apply_twisted(a, b, y):
    # Fresh inverse from y and the split pair. Pad y by one zero, apply
    # Bez(C,B), project low and cancel the rank-one term from X B.
    c = compose(a, b)
    u = conv(c[1:], y[::-1])[16:]
    v = conv(b[1:], y[::-1])[16:]
    m = conv(c, v) ^ conv(b, u)
    assert not m[18:].any()
    z = np.bitwise_xor.reduce(M(b[:-1], y), axis=0)
    eq(m[-len(m)+17], M(b[17], z))
    return m[:17] ^ M(b[:-1], z)


def forward(d, p):
    x = root[d]
    a, b = x[::2], x[1::2]
    w = root[p]
    top = M(w[-1], inv[b[17]])
    payload = np.vstack((w[:34:2] ^ M(top, b[:-1]), w[1:34:2]))
    out, stats = solve(a, b, payload)
    L = zeros(35, len(top))
    L[:34:2], L[1:34:2], L[-1] = out[:17], out[17:], top
    return j.dw.apply(d, L), L, stats


def backward(d, k):
    x = root[d]
    a, b = x[::2], x[1::2]
    z = root[k[::-1]]
    l = j.ag.solve(z[:34], x[::-1], 34)
    top = z[34] ^ np.bitwise_xor.reduce(M(a[1:], l[1::2]), axis=0)
    v = apply_twisted(a, b, l[::2])
    u = apply_twisted(a, b, l[1::2])
    p = zeros(35, len(top))
    p[:34:2] = sq(u ^ M(b[:-1], top))
    p[1:34:2] = sq(v)
    p[34] = sq(M(b[-1], top))
    return p, np.vstack((l, top))


def locator(roots):
    # X^(35-m) prod(X+r).
    m, n = roots.shape
    d = zeros(36, n)
    d[-1] = 1
    for i, x in enumerate(roots):
        d[34-i:35] ^= M(d[35-i:], x)
    return d


def example(roots):
    v = np.asarray(roots, Z)[:, None]
    assert len(v) == len(set(map(int, v[:, 0]))) and (v > 0).all() and (v < 4096).all()
    d = locator(v)
    p = zeros(35, 1)
    for i in range(len(v)):
        p ^= M(i+1, locator(np.delete(v, i, 0))[1:])
    k, l, stats = forward(d, p)
    pp, ll = backward(d, k)
    eq(pp, p)
    eq(ll, l)
    val = zeros(len(v))
    for c in k[::-1]:
        val = M(val, v[:, 0]) ^ c[0]
    eq(val, np.arange(1, len(v)+1, dtype=Z))
    return dict(roots=list(map(int, roots)), size=18-int(stats['s'][0]),
                C0=stats['C0'][:, 0].tolist(), B_mod_q_zero=bool(stats['B_bad'][0]),
                t0=int(stats['first_moment'][0]), gaps=int(stats['gaps'][0]),
                biggest=int(stats['max_block'][0]))


def find_b():
    # Seek D'/D=0 at q. For 35 distinct roots choose 33, enumerate
    # the 34th then use the inverse sum to get the last one uniquely.
    a = np.arange(4096, dtype=Z)
    norm = sq(a) ^ a ^ DELTA
    assert norm.all()
    pin = np.vstack((M(a ^ 1, inv[norm]), inv[norm]))
    for start in range(1, 200):
        fixed = np.arange(start, start+33, dtype=Z)
        v = np.bitwise_xor.reduce(pin[:, fixed], axis=1)
        z = pin ^ v[:, None]
        norm = sq(z[0]) ^ M(z[0], z[1]) ^ M(DELTA, sq(z[1]))
        hit = np.flatnonzero((norm == z[1]) & (norm != 0))
        for i in hit:
            last = int(M(z[0, i] ^ z[1, i], inv[norm[i]]))
            roots = fixed.tolist()+[int(i), last]
            if 0 not in roots and len(set(roots)) == 35:
                rec = example(roots)
                assert rec['B_mod_q_zero'] and any(rec['C0'])
                return rec
    raise AssertionError('no split derivative witness')



def old_cases():
    # Fixed public examples. Regenerate each padded locator from its roots.
    path = LAB / 'free_width_arch_12' / 'receipts'
    a, b = [json.loads((path/(name+'.json')).read_text(encoding='utf-8-sig'))['VERIFIED']
            for name in ('exceptional', 'second_support')]
    rows = [a['directed']['chosen_place']]
    for group in (a, b):
        rows.extend(group['support_holdout']['examples'])
    assert len(rows) == 8
    return rows


def original_clock(d):
    # Independent old pivot check (only a diagnostic, never a choice in S3).
    x = root[d]
    a, b = x[::2], x[1::2]
    c = a[:17] ^ M(b[:17], M(a[17], inv[b[17]]))
    for k in range(17, 1, -1):
        v = qr(c)[:2]
        if not v.any():
            return k if c.any() else 0
        ratio = kmul(kinv(v), qr(b)[:2])
        r = qr(b ^ conv(c, ratio))
        assert not r[:2].any()
        b, c = c, r[2:]
    return 0


def stress_basis(a, b, orders):
    # Both coordinate bases separately, plus the zero vector.
    n = len(orders)
    e = np.tile(np.hstack((eye(34), zeros(34, 1))), (1, n))
    s = np.repeat(orders, 35)
    e[(np.arange(34) % 17)[:, None] < s] = 0
    x = np.repeat(a, 35, axis=1)
    y = np.repeat(b, 35, axis=1)
    out, st = solve(x, y, e)
    eq(st['s'], s)
    assert not out[(np.arange(34) % 17)[:, None] < s].any()
    eq(apply_twisted(x, y, out[17:]), e[:17])
    eq(apply_twisted(x, y, out[:17]), e[17:])
    u, v = j.apply_pair(x, y, out[17:], out[:17])
    eq(np.vstack((u, v)), e)
    return dict(pairs=n, columns=35*n, active_basis=int(2*sum(17-int(k) for k in orders)),
                blocks=hist(st['max_block']), failed=0,
                output_sha=hashlib.sha256(j.canonical_bytes(out)).hexdigest()), st


def constructed_gaps():
    # Algebraic tests, NOT alleged split supports. C=X^18, B=(Q P mod C)
    # normalized to leading coefficient one. P has degree 18-h and is a
    # unit at zero. Then t_0 ... t_(h-2) vanish, t_(h-1) is nonzero.
    q = qpow(17)
    cases = []
    for h in range(1, 19):
        for factor in (2, 3):
            b = q[:18].copy()
            if h < 18:
                b[18-h:] ^= M(factor, q[:h])
            if b[17]:
                break
        assert b[0] and b[17]
        b = M(b, inv[b[17]])
        a = M(KAPPA, b)
        a[1:] ^= b[:-1]
        cases.append((a, b))
    return [np.stack(p, axis=-1) for p in zip(*cases)]


def directed():
    chosen = find_b()
    real = []
    for row in old_cases():
        roots = row['roots']
        v = example(roots)
        k = original_clock(locator(np.asarray(roots, Z)[:, None]))
        assert k == row['first_nonunit_m']
        v['old_first_failure'] = k
        real.append(v)
    # Coverage of every padding power, including empty and full support.
    normal = [example(range(1, n+1)) for n in range(36)]
    columns = real + normal + [chosen]
    dd = np.hstack([locator(np.asarray(rec['roots'], Z)[:, None]) for rec in columns])
    aa, bb = root[dd[::2]], root[dd[1::2]]
    report, stats = stress_basis(aa, bb, j.first(dd)//2)
    assert stats['C0'].any(0).all()
    a, b = constructed_gaps()
    syn, ts = stress_basis(a, b, zeros(18))
    eq(compose(a, b), np.repeat(eye(19)[:, 18:], 18, axis=1))
    assert all(ts['events'][(0, h)] == 35 for h in range(1, 19))
    assert np.all(ts['max_block'][-35:] == 18)
    # R11's higher multiplicities in the original chart, kept separate.
    art = []
    for k in range(1, 9):
        for s in range(17-2*k):
            a = zeros(18)
            a[s:s+2*k+1] = qpow(k)
            art.append((a, eye(18)[17], s))
    a, b, s = (np.array(x, Z).T for x in zip(*art))
    assert compose(a, b).shape == (19, 64)
    oldart, _ = stress_basis(a, b, s)
    print('VERIFIED split and formal tests', len(columns), len(art)+18, flush=True)
    return dict(original_R12=real, split_q_divides_B=chosen, all_padding_0_to_35=True,
                split_basis=report, artificial_initial_blocks_1_to_18=syn,
                artificial_old_multiplicities_1_to_8=oldart,
                initial_block_sizes={str(h):ts['events'][(0,h)] for h in range(1,19)})


def hist(v):
    return {str(k):int(n) for k, n in zip(*np.unique(v, return_counts=True))}


def tidy(x):
    return {str(k): int(x[k]) for k in sorted(x)}


def cpu_scan(output):
    # Reuse R10's physical UNWEIGHTED scanner only. Its oracle is regenerated
    # from the original weighted support draw and NEVER enters our core.
    import dense_scan as sc
    n = len(output)
    assert output.shape == (102400, 71)
    w = [list(range(12*i, 12*i+12)) for i in range(71)]
    planes = [0]*852
    for pos in range(0, n, 4096):
        chunk = sc.pack(output[pos:pos+4096].T.astype(Z))
        assert len(chunk) == 852
        for bit, val in enumerate(chunk):
            planes[bit] |= val << pos
    s = sc.g.ExactGateSim(planes.copy(), n, 11, 852)
    before = s.v.copy()
    oracle = sc.reference(False)
    goal, report = sc.inspect_scan(s, w[:36], w[36:], oracle, int(oracle[1].sum()))
    assert s.phase == goal and before == s.v
    s.check_clean()
    assert s.live == 852 and s.peak == 863
    assert s.next_mid == 45045 and s.hmr_checked_lanes == s.next_mid*n
    assert s.t_count() == 45045
    report.update(rows=n, peak_Q=s.peak, hmr_lane_pairs=s.hmr_checked_lanes,
                  failed_hmr=0, dirty_ancillas=0, restored_D_K=True,
                  scope='Standalone pre-existing R10 dense scan from our D,K only. No S3 gates.')
    print('VERIFIED independent dense scan', n, report['root_incidents'], s.hmr_checked_lanes, flush=True)
    return report

def index_control(tape):
    # The nonfinal polynomials can themselves be unwound with the quotient
    # digits. No inverse claim for the temporary calculation at gate level.
    return Counter({f'{n}+{w}':ct for (n, w), ct in tape.items()})


def reference_batches():
    rows, p = j.dw.data()
    assert not p.flags.writeable and not rows.flags.writeable
    raw = j.data6()
    assert not raw.flags.writeable
    cut = None
    start = 0
    reports = {}
    scan_in = np.empty((102400, 71), np.uint16)
    ref = json.loads((LAB/'free_width_arch_09'/'receipts'/'dual35.json').read_text(encoding='utf-8-sig'))['VERIFIED']
    for name, count in (('historical', 14), ('directed', 664), ('weighted', 102400)):
        hashes = {k:hashlib.sha256() for k in ('DP','DK','L','returned_DP','moments','r','sigma')}
        histograms = {k:Counter() for k in ('s','max_block','blocks','cost','gaps')}
        ev, counts, examples = Counter(), Counter(), {}
        for pos in range(0, count, 2048):
            span = min(count-pos, 2048)
            sl = slice(start+pos, start+pos+span)
            d = rows[sl, :36].T.astype(Z)
            pp = p[sl].T.astype(Z)
            # Only d and pp enter the forward transformation.
            k, l, st = forward(d, pp)
            # Compare AFTER S3 with independent canonical outputs.
            expected = rows[sl, 71:].T.astype(Z)
            eq(k, expected)
            eq(st['s'], j.first(d)//2)
            assert st['C0'].any(0).all()
            # Xor the consumed RHSs with S J S^T of the new ones. The
            # old register would be all-zero at this cut.
            x = root[d]
            a, b = x[::2], x[1::2]
            w = root[pp]
            u, v = j.apply_pair(a, b, l[1:34:2], l[:34:2])
            eq(u, w[:34:2] ^ M(b[:17], l[-1]))
            eq(v, w[1:34:2])
            # Independent inverse uses only the actual output, not s or
            # any retained pivots. Then recompute the new register to
            # clear its copy, without using the previous schedule.
            p2, l2 = backward(d, k)
            eq(l2, l)
            eq(p2, pp)
            recovered = root[p2]
            rhs = np.vstack((recovered[:34:2] ^ M(b[:17], l2[-1]), recovered[1:34:2]))
            redo, replay = solve(a, b, rhs, audit=False)
            blank = np.vstack((l2[:34:2], l2[1:34:2])) ^ redo
            assert not blank.any()
            eq(replay['gaps'], st['gaps'])
            eq(replay['r'], st['r'])
            # Independently compare all 70 original moments in their
            # native order. No supplied moment enters the inverse.
            source = raw[j.COHORTS[name]][pos:pos+span, :70].T.astype(Z)
            eq(j.series(d[::-1], source, 70), np.vstack((p2[::-1], zeros(35, span))))
            if name == 'weighted':
                scan_in[pos:pos+span] = np.vstack((d,k)).T
                if pos+span == count:
                    cut = affine_cut(d, k, st)
            for key, v in zip(hashes, (np.vstack((d, pp)),np.vstack((d, k)), l,
                                      np.vstack((d, p2)), source, st['r'], st['sigma']), strict=True):
                hashes[key].update(j.canonical_bytes(v))
            for key in histograms:
                val, ct = np.unique(st[key], return_counts=True)
                histograms[key].update({int(i):int(jj) for i,jj in zip(val,ct)})
            ev.update(index_control(st['events']))
            active = (st['gaps'] != 0)
            defect0 = st['first_moment'] == 0
            counts.update(rows=span, t0_zero=int(defect0.sum()), gap_rows=int(active.sum()),
                          last_corner_required=int((st['r'][17]!=0).sum()),
                          B_zero_at_q=int(st['B_bad'].sum()), singular_padded=int((st['s']>0).sum()),
                          missing_scalar_pivots=int((18-st['s']-st['blocks']).sum()),
                          root_incidences=int((35-j.first(d)).sum()))
            for tag, mask in (('zero_first',defect0),('late',active & ~defect0),
                              ('full_rank_zero_first',defect0 & (st['s']==0))):
                if tag in examples or not mask.any():
                    continue
                i = int(np.flatnonzero(mask)[0])
                examples[tag] = dict(row_zero_based=pos+i, s=int(st['s'][i]),
                    D=d[:, i].tolist(), C_at_q=st['C0'][:,i].tolist(), t0=int(st['first_moment'][i]),
                    gap_mask=int(st['gaps'][i]), block=int(st['max_block'][i]))
        start += count
        dig = {k:v.hexdigest() for k,v in hashes.items()}
        expected = ref['cohorts'][name]['hashes']
        assert dig['DP'] == dig['returned_DP']
        assert dig['DK'] == expected['all_D_K'] and dig['L'] == expected['dual']
        assert counts['rows'] == count
        reports[name] = dict(counts=dict(counts), SHA256=dig, examples=examples,
                             histograms={k:tidy(v) for k,v in histograms.items()}, events=tidy(ev),
                             failed_values=0, failed_inverse=0, failed_word_clears=0, failed_certificates=0)
        print('VERIFIED', name, dict(counts), tidy(histograms['max_block']), flush=True)
    assert start == 103078
    return reports, scan_in, cut

def affine_cut(d, k, st):
    # Measured binary rank with the constant 1, just like R14's cut test.
    # This tests retaining the full reusable kernel by linear access only.
    n = d.shape[1]
    assert n == 2048
    cols = [0]*n
    def add(v):
        while v:
            i = v.bit_length()-1
            if not cols[i]:
                cols[i] = v
                return 1
            v ^= cols[i]
        return 0
    def ranks(*parts):
        cols[:] = [0]*n
        add((1 << n)-1)
        result = []
        for x in parts:
            v = np.asarray(x, dtype='<u2', order='C')
            bits = np.unpackbits(v.view(np.uint8).reshape(len(x), n, 2), axis=-1, bitorder='little')
            planes = np.packbits(bits[:, :, :12].transpose(0, 2, 1), axis=-1, bitorder='little')
            result.append(sum(add(int.from_bytes(row,'little')) for row in planes.reshape(-1,n//8)))
        return result
    y = np.vstack((d,k))
    rs = ranks(y, st['sigma'][:33])
    rr = ranks(y, st['r'])
    return dict(sample='last 2048 weighted rows', s=hist(st['s']),
                DK_sha256=hashlib.sha256(j.canonical_bytes(y)).hexdigest(),
                affine_wire_rank_DK=rs[0], additional_sigma=rs[1], additional_r=rr[1],
                need_DK_sigma=sum(rs), need_DK_r=sum(rr), ceiling=889,
                scope='Simultaneous affine recovery of both DK and the designated full vector, one free constant.')


def accounting():
    # Exhaust all compositions via an exact dynamic program (no sampling).
    @cache
    def maximum(n, prev, d):
        options = [step_cost(n, d-n, prev, True)]
        for w in range(1, d-n):
            options.append(step_cost(n,w,prev,False) + maximum(n+w,n,d))
        return max(options)
    bysize = [maximum(0,0,d) for d in range(1,19)]
    ordinary = [step_cost(n,1,max(0,n-1),n==17) for n in range(18)]
    assert sum(ordinary) == 596 == max(bysize)
    # Verify both public product tensors used by the projection. For every
    # pair i,j of monomials, the interpolation is the unit at power i+j.
    for n in (33, 34, 51):
        v, vi = vand(n)
        eq(lin(vi,v),eye(n))
        for i in range(n):
            eq(M(v[:, i:i+1], v[:, :n-i]), v[:, i:])
    word = dict(max_M_by_d=bysize, max_I=18, ordinary_step_M=ordinary,
                ordinary_total_M=sum(ordinary), ordinary_I=18, reciprocal_extension_products=42,
                reciprocal_precision=list(PREC), tensor_widths=[33,34,51])
    gen_M = 3 + 2*51 + max(bysize)
    gen_E, gen_I = 42, 19
    transport = 2*(2*33+4*34)
    proxy = {}
    for price in (0, 51, 102):
        generator = gen_M*42 + gen_E*99 + gen_I*price
        proxy[str(price)] = dict(generator=generator, twice=2*generator+transport*42,
                                  four_times=4*generator+transport*42,
                                  slack_twice_at_105k=105000-2*generator-transport*42,
                                  slack_four_at_105k=105000-4*generator-transport*42,
                                  slack_four_vs_R20=157980-4*generator-transport*42)
    proj = dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
        full_T=None, full_Q=None, exact_T=None, exact_Q=None, S3_HMR=None, target_achieved=False,
        kernel=dict(M=gen_M, E=gen_E, I=gen_I, precompute_inverse_M_I=[3,1],
                    two_evaluation_products_M=102, central_M=596, central_I=18),
        transport_both_M=transport, transport_both_proxy=transport*42, forward_Hankel_M=66,
        inverse_SJSt_M=136, price_M=42, price_E=99, by_assumed_I_price=proxy,
        target=105000, R20=157980, R12_without_exceptions=104476, Q_comparison=889,
        admissible_per_generator_twice=(105000-transport*42)//2,
        admissible_per_generator_four_times=(105000-transport*42)//4,
        interpretation='Word proxy, no S3 gate claim. Two generator charges require sharing across the scan or cheap erasure. Four charge explicit recomputation and reversal. Neither includes coherent scheduling, movement, rank tests, scratch, HMR or their width tradeoff.',
        missing=['coherent lookahead and shifts by s', 'compact reversible kernel and payload update',
                 'gate synthesis, peak and all S3 HMR signs', 'integration and qualification'])
    return word, proj


def main():
    word, proj = accounting()
    trials = directed()
    reports, sample, cut = reference_batches()
    assert reports['weighted']['counts']['t0_zero'] > 0
    assert cut['need_DK_sigma'] > 889
    print('VERIFIED affine ranks', cut, flush=True)
    physical = cpu_scan(sample)
    base = json.loads((LAB/'free_width_arch_10'/'receipts'/'dense_scan.json').read_text(encoding='utf-8-sig'))['VERIFIED']['physical']
    for key in ('phase_sha','support_sha','mask_sha','phase_negative','root_incidents'):
        assert base[key] == physical[key]
    verified = dict(license='Apache-2.0', scope='Fixed public VQCC DQI. S3 on words, separately a physical unweighted R10 scan only.',
                    interface='D*, P* -> D*, canonical K -> D*, P*. No external pivot, degree or root input.',
                    q=[2048,1,1], kappa=KAPPA, rows=103078, cohorts=reports,
                    directed=trials, rank_witness=cut, word_ledger=word, scan_only=physical)
    hand = dict(license='Apache-2.0', build=False, net_saving=None, new_score=None,
                exact_T=None, exact_Q=None, target_achieved=False,
                technique='17 reciprocal coefficients, corrected Hankel functional, final inverse column with lookahead',
                interface=verified['interface'], weighted=reports['weighted']['counts'],
                rows=103078, scan_only=physical, rank_witness=cut, word_ledger=word,
                counterexample=trials['split_q_divides_B'], projected=proj,
                runner=r'python -I -B ..\guard.py check.py')
    for file, payload in [('receipt.json',dict(VERIFIED=verified, PROJECTED=proj)),('handoff.json',hand)]:
        Path(file).write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED records saved', flush=True)


if __name__ == '__main__':
    main()

