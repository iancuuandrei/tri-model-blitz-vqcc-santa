# SPDX-License-Identifier: Apache-2.0
"""Packed Euclidean slides for the two 17x17 inverse Gram blocks of chart.py.

Original work for the local council. The GF, chart, tower and gate interfaces
are imported read-only (Apache-2.0, chair and neon_walk, based on the source76
work credited there to Syed Asad Ali / Matt Liston / Arena).
Only the 70-word trace interface is simulated. No verifier, files or oracle
from the competition are needed. The input archives are replay fixtures only.
"""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'chair'))
from core import (np, ROOT, S, I, mul, sq, sha, read, data, degree, batches,
                  hashlib, collections, json, digest, limits, COST, score, math)
from direct import psum
from pivot import TestSim, g, bitpack, zero, add, xorprod, payprod, inv_into, mulTerms
from chart import triangular, plan, equal

N = 17
CBASE = 840
SPARE = 2*12 + N + 1 + 12 + 30 + 12
assert CBASE + SPARE == 936


def pricing():
    """Disjoint physical charges. A conditional slide costs the same on false."""
    outer = read(ROOT/'receipts'/'chart.json')['VERIFIED']['chart']['chart_T']
    assert outer == 31584 and plan(N, 1)[0] == 54
    T = collections.Counter()
    H = collections.Counter()
    T['b_in_out'] = T['two_rhs_boundary'] = 2 * plan(N, 1)[0] * 42
    for s in range(N):
        for t in range(s+1, N+1):
            d = t-s
            # Set f_t and later erase it, always with f_s and intermediate flags.
            nf = int(s > 0) + d-1
            T['normal_flags'] += 2*(max(0, nf-1)+11+int(nf>0))
            H['normal_flags'] += 2*(max(0, nf-1)+10+int(nf>0))
            # Both traversals include an edge iff nonterminal, one otherwise.
            rows = [d, d]
            if t < N:
                T['swap_generators'] += 2*(N+1)*12
                rows.append(d+1)
            for packet in [rows] + ([[d+1]] if t < N else []):
                T['edge'] += int(s>0)
                H['edge'] += int(s>0)
                T['two_masked_reciprocals'] += 2*(12+66)
                H['two_masked_reciprocals'] += 2*(12+30)
                for k in packet:
                    part = 'data' if k == d else 'generators'
                    T[part+'_tails'] += k*(N-d)*42
                    T[part+'_high'] += k*(3*42+12)
                    H[part+'_high'] += k*24
                    T['reverse_top'] += (k//2)*12
    front = read(ROOT/'receipts'/'screen.json')['PROJECTED']
    rows = (ROOT/'receipts'/'screen.csv').read_text(encoding='utf-8-sig').splitlines()
    import csv
    table = list(csv.DictReader(rows))
    assert len(table) == 262 and int(table[0]['front_T']) == front['DK_best']['front_T']
    # Optimistic model: a separately evaluated bilinear low update of a
    # generic row of width n-1 has rank >= n-1 (fix quotient = 1).
    low = (2*N+2*(N-1))*(N-1)
    assert low == 1056
    ceilings = []
    for row in table:
        q = int(row['Q'])
        fc = int(row['front_T'])
        left = limits(q)['DK']-fc-outer
        ceilings.append(dict(Q=q, front_model_both_T=fc, middle_exclusive_T=round(left, 6),
                             max_symmetric_products_each=math.ceil(left/84)-1))
    v = sum(T.values())
    hypothetical = lambda q: round(score(q, COST + outer + 2*v), 9)
    return dict(chart_both_T=outer, middle_each_T=v, middle_each_HMR=sum(H.values()),
                T_by_stage_each=dict(T), HMR_by_stage_each=dict(H),
                per_direction_including_chart_T=v+outer//2, total_with_chart_T=outer+2*v,
                formal_peak_Q=CBASE+SPARE, rows_compared=len(ceilings),
                separate_low_generic_products_each=low, separate_low_generic_both_T=84*low,
                max_screen_residual=max(ceilings, key=lambda x:x['middle_exclusive_T']),
                same_width_screen_residual=ceilings[CBASE+SPARE-889],
                even_with_free_front_counterfactual_B=hypothetical(CBASE+SPARE))


def times_monic(a, x):
    # Reversed positive part [A sum x_j X^(-1-j)]_+, length n.
    u = x.copy()
    for i in range(1, N):
        u[i] ^= psum(mul(a[-1-i:-1], x[:i]))
    return u


def series(a, b, count):
    # Reference or fixture generation only, never serve the tail to the circuit.
    v = np.zeros((count, a.shape[1]), np.int32)
    v[:N] = b[::-1]
    for j in range(1, count):
        r = min(j, N)
        v[j] ^= psum(mul(a[-1-r:-1], v[j-r:j]))
    return v


def word_slide(u, v, m, s):
    """Same primitive on a passive generator or RHS. High slots are reused."""
    k = len(v)-m-s
    assert k > 0 and u[m].all() and u[-1-s].all()
    w = v.copy()
    for j in reversed(range(k)):
        z = w[m+j] = mul(w[m+j], I[u[m]])
        if m:
            w[j:m+j] ^= mul(u[:m], z)
        if j < s:
            w[len(w)-s:len(w)-j] ^= mul(u[len(u)-s+j:], z)
    for j in range(k):
        z = w[m+j].copy()
        L = min(s, j)
        if L:
            w[m+j-L:m+j] ^= mul(u[-1-s+L:-1-s:-1], z)
        w[m+j] = mul(z, u[-1-s])
    w[m:m+k] = w[m:m+k][::-1]
    return w


def walk(a, b, x, back, hist):
    # This independent word check uses semantic cuts. The gate solver below
    # allocates f[1]..f[17] and never receives any selections from here.
    assert np.all(a[-1] == 1) and len(b) == N and x.shape == (2,N,len(a[0]))
    out = np.empty_like(x)
    u = np.vstack([b, a[-1:]])
    v = a.copy()
    def descend(s, u, v, y, ids):
        deg = degree(u[:N-s])
        for m0 in np.unique(deg):
            m = int(m0)
            assert m >= 0
            d = N-s-m
            mask = deg == m
            ix = slice(None) if mask.all() else mask
            l, r, work = u[:,ix], v[:,ix], y[:,:,ix]
            assert (mul(l[-s-1], r[N-s]) == 1).all()
            hist[s,d] += int(mask.sum())
            if not back:
                work = np.array([word_slide(l, row, m, s) for row in work])
            if m:
                nxt = word_slide(l, r, m, s)
                ans, nl, nr = descend(s+d, nxt, l, work, ids[ix])
                r0 = word_slide(nr[::-1], nl[::-1], s, m)[::-1]
                assert np.array_equal(nr, l) and np.array_equal(r0, r)
                work = ans
            if back:
                work = np.array([word_slide(l[::-1], row[::-1], s, m)[::-1] for row in work])
            out[:,:,ids[ix]] = work
        return out[:,:,ids], u, v
    return descend(0, u, v, x, np.arange(x.shape[-1]))[0]


def reduced(a, b, dual, *, back=False, hist=None):
    """Drop-in word replacement for chart.reduced(a, b, dual).

    b is exactly the numerator argument in chart.raw. The actual wire routine
    charges its conversion from h and its restoration as part of the middle.
    """
    hist = collections.Counter() if hist is None else hist
    if not back:
        w = np.array([times_monic(a, row)[::-1] for row in dual[::-1]])
        return walk(a, b, w, False, hist)[:,::-1]
    w = walk(a, b, dual[:,::-1], True, hist)
    return np.array([series(a, row, N) for row in w[::-1]])


def certify(a, h, x, hist):
    b = times_monic(a, h)[::-1]
    y = reduced(a, b, x, hist=hist)
    assert np.array_equal(reduced(a, b, y, back=True), x)
    full = series(a, b, 2*N-1)
    assert np.array_equal(full[:N], h)
    for j in range(N):
        assert np.array_equal(np.bitwise_xor.reduce(mul(full[j:j+N], y[::-1]), axis=1), x[:,j])
    return y


def fredkin(sim, c, u, v):
    for a,b in zip(u,v,strict=True):
        sim.cx(a,b)
        sim.ccx(c,b,a)
        sim.cx(a,b)


def mask_into(sim, sel, y):
    w = sim.alloc(12)
    for a, b in zip(y, w, strict=True):
        sim.ccx(sel, a, b)
    return w


def pay_mask(sim, sel, y, w):
    mids = sim.hmr(w)
    for j, a in zip(mids, y, strict=True):
        sim.pay_cz(j, sel, a)
    sim.settle(mids)


def masked_inverse(sim, c, x):
    w = mask_into(sim, c, x)
    inv, erase = inv_into(sim, w)
    def finish():
        erase()
        pay_mask(sim, c, x, w)
    return inv, finish


def gate_slide(sim, c, u, rows, m, s):
    """Fixed gates, no degree readout. Invert by reversing wires and swapping m,s."""
    r, p = u[m], u[-s-1]
    alpha, done = masked_inverse(sim, c, r)
    for w in rows:
        k = len(w)-m-s
        # Consume the high quotient from the right, writing z in the same slot.
        for j in reversed(range(k)):
            x = w[m+j]
            z = sim.alloc(12)
            xorprod(sim, alpha, x, z)
            for i in range(m):
                xorprod(sim, z, u[i], w[i+j])
            for i in range(s-j):
                xorprod(sim, z, u[-1-i], w[-1-i-j])
            xorprod(sim, z, r, x)
            add(sim, z, x)
            pay_mask(sim, c, x, z)
    done()
    beta, done = masked_inverse(sim, c, p)
    for w in rows:
        k = len(w)-m-s
        # High part of P*z: every destination j'<j has already been scaled.
        for j in range(k):
            x = w[m+j]
            z = mask_into(sim, c, x)
            for i in range(max(0, s-j), s):
                xorprod(sim, z, u[-1-i], w[m+i+j-s])
            xorprod(sim, z, p, x)
            add(sim, z, x)
            mids = sim.hmr(z)
            payprod(sim, beta, x, mids)
            sim.settle(mids)
        for j in range(k//2):
            fredkin(sim, c, w[m+j], w[m+k-j-1])
    done()


def toggle_target(sim, f, u, s, t):
    """Toggle f_t on f_s & no earlier selected edge & nonzero R_(17-t)."""
    neg = f[s+1:t]
    for b in neg:
        sim.x(b)
    controls = ([f[s]] if s else []) + neg
    stack = []
    tag = controls[0] if controls else None
    for bit in controls[1:]:
        anc = sim.alloc(1)
        sim.ccx(tag, bit, anc)
        stack.append((tag, bit, anc))
        tag = anc
    if tag is None:
        sim.x(f[t])
    else:
        sim.cx(tag, f[t])
    zero(sim, u[N-t], f[t], tag)
    for left, right, anc in reversed(stack):
        mids = sim.hmr(anc)
        sim.pay_cz(mids[0], left, right)
        sim.settle(mids)
    for b in neg:
        sim.x(b)


def gate_reduced(sim, a, h, rhs, back=False):
    """The actual interface: a=(A16..A0), h=(h1..h17), rhs in two lanes.

    Never asks for a numerator, missing moment, degree, history or quotient.
    """
    assert len(a) == len(h) == N and [len(row) for row in rhs] == [N, N]
    before = sim.t_count(), sim.next_mid
    triangular(sim, a, h, 1)
    if not back:
        for x in rhs:
            triangular(sim, a, x, 1)
    for x,y in zip(*rhs, strict=True):
        sim.swap(x,y)
    data_rows = [row[::-1] for row in rhs]
    one_u, one_v = sim.alloc(12), sim.alloc(12)
    sim.x(one_u[0])
    sim.x(one_v[0])
    u = h[::-1]+[one_u]
    v = a[::-1]+[one_v]
    f = [None] + sim.alloc(N)

    def visit(s, t, leave):
        if not leave:
            toggle_target(sim, f, u, s, t)
        many = t < N
        if many or back == leave:
            if s:
                c = sim.alloc(1)
                sim.ccx(f[s], f[t], c)
            else:
                c = f[t]
            if leave and many:
                fredkin(sim, c, sum(u, []), sum(v, []))
            rows = (data_rows if back == leave else []) + ([v] if many else [])
            if leave:
                gate_slide(sim, c, u[::-1], [row[::-1] for row in rows], s, N-t)
            else:
                gate_slide(sim, c, u, rows, N-t, s)
            if not leave and many:
                fredkin(sim, c, sum(u, []), sum(v, []))
            if s:
                mids = sim.hmr(c)
                sim.pay_cz(mids[0], f[s], f[t])
                sim.settle(mids)
        if leave:
            toggle_target(sim, f, u, s, t)

    edges = [(s,t) for s in range(N) for t in range(s+1,N+1)]
    for s,t in edges:
        visit(s,t,False)
    flags = [sim.v[z] for z in f[1:]]
    for s,t in reversed(edges):
        visit(s,t,True)
    sim.release(f[1:])
    sim.x(one_u[0])
    sim.x(one_v[0])
    sim.release(one_u+one_v)
    triangular(sim, a, h, 1, True)
    if back:
        for x in rhs:
            triangular(sim, a, x, 1, True)
    sim.check_clean()
    return sim.t_count()-before[0], sim.next_mid-before[1], flags


def chart_values(D, low, hist):
    a,B = S[D[1::2]], S[D[::2]]
    gamma = B[-1]
    h = series(a, (B ^ mul(a, gamma))[:-1], N)
    full = np.vstack([gamma, h])
    mu = S[low]
    dual = mu.copy()
    for i in range(1,35):
        dual[i] ^= psum(mul(full[:(i+1)//2], mu[:i][::-2]))
    x = np.array([dual[1::2], dual[2::2]])
    y = certify(a, h, x, hist)
    vals = dual.copy()
    vals[1::2], vals[2::2] = y
    w = vals.copy()
    for i in range(34):
        tail = vals[i+1::2]
        w[i] ^= psum(mul(full[:len(tail)], tail))
    # Reversed generator wires and both unmodified singleton words, then all RHS.
    return np.vstack([a[:-1][::-1], full, dual]), vals, sq(w), full


def fixtures():
    src = np.load(ROOT/'tmp'/'S.npy', allow_pickle=False, mmap_mode='r')
    gold = read(ROOT/'receipts'/'chart.json')['VERIFIED']
    direct = read(ROOT/'receipts'/'direct.json')['VERIFIED']
    assert sha(src) == direct['raw_70_moments_sha256']
    ref = data()
    assert ref.shape[0] == src.shape[0] == 102414
    h_hash, sol_hash = hashlib.sha256(), hashlib.sha256()
    start = np.zeros((70, len(src)), np.uint16)
    end = np.zeros((35, len(src)), np.uint16)
    hist = [collections.Counter(), collections.Counter()]
    for pos,b in batches(src, 4096):
        sl = slice(pos, pos+len(b))
        D = ref[sl,:36].T.astype(np.int32)
        D = mul(D, I[D[-1]])
        start[:,sl], end[:,sl], k, hdr = chart_values(D, b[:,:35].T.astype(np.int32), hist[int(pos>=102400)])
        h_hash.update(hdr.T.astype(np.uint16).tobytes())
        sol_hash.update(np.vstack([D[:35], k]).T.astype(np.uint16).tobytes())
    assert sol_hash.hexdigest() == gold['monic_D_K_sha256']
    assert h_hash.hexdigest() == gold['h_sha256']
    assert sum(v for (s,d),v in hist[0].items() if d>1) == 409
    assert sum(v for (s,d),v in hist[1].items() if d>1) == 0
    return start, end, hist, dict(h_sha256=h_hash.hexdigest(), monic_D_K_sha256=sol_hash.hexdigest(),
                                 native_sha256=gold['sha_input'], raw_70_sha256=direct['raw_70_moments_sha256'])


def directed():
    # Build rational functions with every possible internal and terminal edge,
    # including a single jump of 17 and several successive long jumps.
    rng = np.random.default_rng(763417)
    polys, flags = [], []
    for s in range(N):
        for t in range(s+1,N+1):
            ds = [x for x in (s,t-s,N-t) if x]
            u = np.ones(1,np.int32)
            v = np.zeros(1,np.int32)
            for d in reversed(ds):
                q = rng.integers(0,4096,size=d+1,dtype=np.int32)
                q[-1] = rng.integers(1,4096)
                w = np.zeros(len(u)+d,np.int32)
                w[:len(v)] = v
                for j,k in enumerate(q):
                    w[j:j+len(u)] ^= mul(u, k)
                u,v = w,u
            a = mul(u, I[u[-1]])
            b = np.zeros(N,np.int32)
            b[:len(v)] = mul(v, I[u[-1]])
            polys.append(np.r_[a,b])
            flags.append([int(j in (s,t,N)) for j in range(1,N+1)])
    copies = 36
    inp = np.repeat(np.array(polys).T, copies, axis=1)
    a,b = inp[:N+1], inp[N+1:]
    h = series(a,b,N)
    x = np.zeros((2,N,len(h[0])), np.int32)
    for k in range(34):
        x[k//N,k%N,k::copies] = 1
    x[:,:,34::copies] = rng.integers(0,4096,(2,N,153),dtype=np.int32)
    x[:,:,35::copies] = rng.integers(0,4096,(2,N,153),dtype=np.int32)
    hist = collections.Counter()
    y = certify(a,h,x,hist)
    assert len(hist) == 153
    gamma, singleton = rng.integers(0,4096,(2,len(h[0])),dtype=np.int32)
    rhs = np.zeros((35,len(h[0])),np.int32)
    rhs[0] = singleton
    rhs[1::2], rhs[2::2] = x
    start = np.vstack([a[:-1][::-1], gamma, h, rhs]).astype(np.uint16)
    rhs[1::2], rhs[2::2] = y
    return start, rhs.astype(np.uint16), np.repeat(np.array(flags,dtype=np.int32).T, copies, axis=1)


class Parities(g.ExactGateSim):
    """Compile the actual 12-bit networks, folding ONLY linear conjugations.

    Independent formal wires 0..35 represent the initial three words. Every
    CCX appends a fresh formal symbol. A CZ_IF is attributed to its own mid.
    No products between nonlinear forms or use of targets as controls allowed.
    """
    def __init__(self):
        super().__init__([1<<j for j in range(36)], 1, 0, 36)
        self.cc = []
        self.cz_form = collections.defaultdict(list)
    def ccx(self,i,j,k):
        assert i<12<=j<24<=k
        self.v[k] ^= 1<<(36+len(self.cc))
        self.cc.append((self.v[i], self.v[j]>>12))
        self.ops['CCX'] += 1
    def pay_cz(self,mid,i,j):
        assert i < 12 <= j < 24 and 0 <= mid < 12
        self.cz_form[self.v[i],self.v[j]>>12].append(mid)
        self.ops['CZ_IF'] += 1


def network():
    value, payment = Parities(), Parities()
    a,b,c = (list(range(i,i+12)) for i in range(0,36,12))
    xorprod(value,a,b,c)
    payprod(payment,a,b,a)
    assert value.v[:24] == payment.v[:24] == [1<<i for i in range(24)]
    assert [v % (1<<36) for v in value.v[24:]] == [1<<i for i in c]
    assert len(value.cc) == len(set(value.cc)) == len(payment.cz_form) == 42
    compiled = []
    for k,(l,r) in enumerate(value.cc):
        outs = [i for i in range(12) if (value.v[24+i]>>(36+k))&1]
        assert outs == sorted(payment.cz_form[l,r])
        compiled.append((tuple(g.bits(l)), tuple(g.bits(r)), tuple(outs)))
    return value.ops, payment.ops, compiled


VALUE_OPS, PAYMENT_OPS, PRODUCT_NET = network()


class GateReplay(TestSim):
    """Execute the actual CCX controls and all distinct CZ_IF contributions.

    The same linear parity is reused for different output CNOTs or mask bits.
    If an entire operand is zero every nonlinear contribution is exactly zero.
    The original counts are always included, also on wholly inactive edges.
    """
    def __init__(self, a):
        super().__init__(a, SPARE, CBASE)
        self.fast = collections.Counter()
    def apply_net(self, left, right, out, terms, pay):
        assert terms is mulTerms[12]
        assert len(set(left+right)) == 24 and self.spare.isdisjoint(left+right)
        if pay:
            assert len(set(out))==12 and all(m in self.hmr_paid for m in out)
            self.ops.update(PAYMENT_OPS)
            target = self.hmr_paid
        else:
            assert len(set(left+right+out)) == 36 and self.spare.isdisjoint(out)
            self.ops.update(VALUE_OPS)
            target = self.v
        x = [self.v[i] for i in left]
        y = [self.v[i] for i in right]
        if not any(x) or not any(y):
            self.fast['payment' if pay else 'value'] += 1
            return
        for L,R,O in PRODUCT_NET:
            l,r = 0,0
            for i in L:
                l ^= x[i]
            for i in R:
                r ^= y[i]
            p = l & r
            for i in O:
                target[out[i]] ^= p
    def emit_bipartite(self,l,r,o,terms):
        if len(l)==12:
            self.apply_net(l,r,o,terms,False)
        else:
            super().emit_bipartite(l,r,o,terms)
    def pay_bipartite_hmr(self,l,r,o,terms):
        if len(l)==12:
            self.apply_net(l,r,o,terms,True)
        else:
            super().pay_bipartite_hmr(l,r,o,terms)


def verify_network():
    # Compare literal gate execution and folded parity execution on a tensor basis.
    ids = np.arange(144,dtype=np.int32)
    fixtures = np.vstack([1<<(ids//12), 1<<(ids%12), (43*ids)%4096])
    ref = TestSim(fixtures, SPARE, CBASE)
    alt = GateReplay(fixtures)
    u,v,w = (list(range(i,i+12)) for i in range(0,36,12))
    for sim in (ref,alt):
        xorprod(sim,u,v,w)
        equal(sim,[u,v,w],np.array([*fixtures[:2], fixtures[2]^mul(*fixtures[:2])]))
        tmp = sim.alloc(12)
        xorprod(sim,u,v,tmp)
        ms = sim.hmr(tmp)
        payprod(sim,u,v,ms)
        sim.settle(ms)
        sim.check_clean()
    assert ref.v == alt.v and ref.ops == alt.ops
    return dict(basis_lanes=144, CCX_block=dict(VALUE_OPS), payment_block=dict(PAYMENT_OPS),
                independent_HMR_checks=alt.hmr_checked_lanes)

def gate_test(start, end, plan_t, expected_flags=None, hist=None):
    state = start.copy()
    state[1:35:2] = start[:N][::-1]
    state[0:35:2] = start[N:35][::-1]
    sim = GateReplay(state)
    q = [list(range(12*i,12*(i+1))) for i in range(70)]
    a = q[1:35:2][::-1]
    h = q[0:35:2][::-1][1:]
    rhs = [q[36::2], q[37::2]]
    initial = sim.v.copy()
    t1,h1,f1 = gate_reduced(sim, a, h, rhs)
    print('gates forward', start.shape[1],t1,h1,sim.peak,dict(sim.fast),flush=True)
    assert (t1,h1)==(plan_t['middle_each_T'], plan_t['middle_each_HMR'])
    assert sim.v[:36*12] == initial[:36*12]
    equal(sim, q[35:], end)
    if expected_flags is not None:
        assert f1 == [bitpack(x)[0] for x in expected_flags]
    if hist is not None:
        for index, flags in enumerate(f1, 1):
            for chunk, (lo,hi) in enumerate(((0,102400),(102400,102414))):
                target = sum(v for (s,d),v in hist[chunk].items() if s+d == index)
                assert ((flags >> lo) & ((1<<(hi-lo))-1)).bit_count() == target
    assert f1[-1] == sim.one
    ops1 = sim.ops.copy()
    ext = 0
    for bit in range(35*12+3,70*12,13):
        ext ^= sim.v[bit]
        sim.z_ext(bit,sim.one)
    after_mask = sim.ops.copy()
    t2,h2,f2 = gate_reduced(sim, a, h, rhs, True)
    assert (t1,h1,f1) == (t2,h2,f2)
    assert sim.v == initial and sim.phase == ext
    sim.check_clean()
    assert sim.peak == CBASE + SPARE
    assert sim.hmr_checked_lanes == 2*h1*start.shape[1]
    ops2 = sim.ops - after_mask
    assert ops1 == ops2, (ops1,ops2)
    print('gates return',t2,h2,sim.peak,dict(sim.fast),flush=True)
    return dict(rows=start.shape[1], forward_T=t1, return_T=t2, aux=SPARE, peak_Q=sim.peak,
                ops_each=dict(ops1), HMR_each=h1, HMR_max_pending=sim.hmr_peak,
                HMR_checks=sim.hmr_checked_lanes, signs_paid_nonzero=sum(sim.nonzero),
                zero_networks_cached=dict(sim.fast), state_errors=0, phase_errors=0, dirty_scratch=0)


def main():
    plan_t = pricing()
    net = verify_network()
    print('price first',plan_t['middle_each_T'], plan_t['formal_peak_Q'],net,flush=True)
    dr,dy,fg = directed()
    probe = gate_test(dr,dy,plan_t,expected_flags=fg)
    ar,ay,hs,nfo = fixtures()
    print('word tests', ar.shape[1], nfo['monic_D_K_sha256'],flush=True)
    full = gate_test(ar,ay,plan_t,hist=hs)
    assert probe['ops_each'] == full['ops_each']
    observations = []
    for group in hs:
        observations.append({f'{s}->{s+d}':v for (s,d),v in sorted(group.items())})
    result = {
        'SPDX-License-Identifier':'Apache-2.0',
        'VERIFIED':dict(
            scope='Fixed gates for the middle only. 840 live qubits including the two untouched words. Actual input has only h1..17. No branch flags or Euclidean data supplied.',
            weighted=102400,historical=14,weighted_skipped_normal=409,historical_skipped_normal=0,
            directed_edges=153,directed_per_edge=36,all_masks_individually_checked=True,
            full=full,directed=probe,net=net,normal_edges=observations,
            fixture_hashes=nfo, middle_input_sha256=sha(ar.T), middle_output_rhs_sha256=sha(ay.T),
            own_check_sha256=digest(Path(__file__)),
            dependencies={p:digest(ROOT/p) for p in ('chair/chart.py','chair/core.py','chair/direct.py','chair/pivot.py','receipts/chart.json','receipts/screen.csv')},
            neon_walk_sha256=digest(ROOT.parent/'s3_chien_s2_council_01'/'neon_walk'/'check.py')),
        'PROJECTED':dict(tariff=plan_t, build=False, net_saving=None, complete_score_B=None, complete_T=None,
                         limits='Only the middle is lowered here. Chart carried unchanged, no S->D or scan in gate simulation. Separate bilinear screen is family-specific.')
    }
    (HERE/'receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',full,flush=True)

if __name__ == '__main__':
    main()

