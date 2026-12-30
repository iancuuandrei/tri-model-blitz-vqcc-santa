# SPDX-License-Identifier: Apache-2.0
"""Fixed Google VQCC DQI public BDD only. Reversible arithmetic on register
words. NumPy lanes, assertions and reference witnesses are not a gate emitter.
Execute only via the round guard. No CLI switches or previous main functions.
"""
from pathlib import Path
import sys
import json
from hashlib import sha256
from collections import Counter
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
sys.path.insert(0, str(LAB / 'free_width_arch_16' / 'chair'))
import reciprocal as ref                 # R16 right product, R13 odd tape/restore
import odd                               # R13 moment recipe
from dense_scan import sampler, powers   # R10 weighted test oracle only
from direct import seq as moments

mul, inv, sq, br = ref.mul, ref.I, ref.sq, ref.br
Z = np.int32
C = 2048
PHI0 = int(sq(C))
N = 35
KTEST = (9, 17)
ROOTS = np.arange(1,4096,dtype=Z)


def eq(x, y):
    assert np.array_equal(x, y), (x.shape, y.shape, np.argwhere(x != y)[:3])


def blob(x):
    return np.ascontiguousarray(x.T, dtype='<u2').tobytes()


def sha(x):
    return sha256(blob(x)).hexdigest()


def jsondict(c):
    return {str(k): int(c[k]) for k in sorted(c)}


def horner(a, x):
    y = np.zeros_like(a[-1] ^ x)
    for c in a[::-1]:
        y = mul(y, x) ^ c
    return y


def q(x):
    return sq(x) ^ x ^ C


def locator(x):
    p = np.ones((len(x)+1, x.shape[1]), Z)
    for i, t in enumerate(x):
        p[1:i+1] = p[:i] ^ mul(p[1:i+1], t)
        p[0] = mul(p[0], t)
    return p


def groups(x):
    for d in np.unique(x):
        yield int(d), np.flatnonzero(x == d)


def zeros(k, n):
    return np.zeros((k,n), Z)


def rank(a):
    t = a.copy()
    i = 0
    for j in range(t.shape[1]):
        hit = np.flatnonzero(t[i:,j])
        if not len(hit):
            continue
        t[[i,i+hit[0]]] = t[[i+hit[0],i]]
        t[i,j:] = mul(t[i,j:], inv[t[i,j]])
        t[i+1:,j:] ^= mul(t[i+1:,j:j+1], t[i,j:])
        i += 1
        if i == len(t):
            break
    return i


def bitrank(words):
    # Rows of a binary matrix, 12 bits per field element.
    basis = {}
    for row in words:
        x = int.from_bytes(np.asarray(row, dtype='<u2').tobytes(), 'little')
        while x:
            k = x.bit_length()
            if k not in basis:
                basis[k] = x
                break
            x ^= basis[k]
    return len(basis)


def simple_pair(raw):
    t, ok = ref.extraction(raw)
    assert ok.all() and (t[-2:] != 0).any(axis=0).all()
    z = ref.pair_word(t)
    return z[:36], z[36:]


def physical_fibres(base, t):
    # Normalize D by scaling the *input* and re-extract. For m=35, scaling
    # moments by u sends D to D/u and leaves the physical G unchanged.
    n = 39
    roots = np.vstack((np.tile(base[:,None], (1,len(t))), t))
    rng = np.random.default_rng(190917)
    x = np.repeat(roots, n, axis=1)
    e = rng.integers(1,4096,x.shape,dtype=Z)
    raw = moments(x,e)
    d, g = simple_pair(raw)
    raw = mul(d[-1], raw)
    D, G = simple_pair(raw)
    eq(G, g)
    eq(D, locator(x))
    ev = horner(D[1::2],sq(x))
    assert ev.all()
    eq(mul(mul(x,q(x)),mul(mul(ev,horner(G,x)),mul(e,d[-1]))), np.ones_like(x))
    dims = [rank(y[:,1:] ^ y[:,:1]) for y in np.split(G,len(t),axis=1)]
    print('AFFINE', Counter(dims), flush=True)
    assert min(dims) == 35
    return dict(rows=len(t)*n, distinct_locators=len(t), companions_each=n,
                physical_D_monic=True, affine_rank_over_F=min(dims),
                scaled_moments_sha256=sha(raw), physical_G_sha256=sha(G))

def prefix_split(x, count, reverse=False, phi=False):
    """Fixed shears x -> [residues, quotient] or back. Ascending coefficients."""
    c = PHI0 if phi else C
    starts = range(0, 2*count, 2)
    for lo in reversed(starts) if reverse else starts:
        indices = range(len(x)-1, lo+1,-1)
        for i in reversed(indices) if reverse else indices:
            x[i-2] ^= mul(c, x[i])
            x[i-1] ^= x[i]


def padding(f, p):
    def order(a):
        grid = br.splitq(a, len(a)//2)
        return np.where(a.any(axis=0), br.first(grid)//2, 40)
    v, w = order(f), order(p)
    h = 2*np.minimum(v,w) + (v>w).astype(Z)
    assert h.max() <= 35
    return h


def add_product(a, b, y):
    if not len(b):
        return
    assert len(y) == len(a)+len(b)-1
    for i, t in enumerate(b):
        y[i:i+len(a)] ^= mul(a,t)


def mul_full(a, z, back):
    # Forward: (low accumulator of length d, x) -> accumulator + a*x.
    # Reverse: high-to-low triangular division, retaining the low residual.
    d = len(a)-1
    assert a[-1].all() and len(z) >= d
    r = range(d,len(z))
    if back:
        r = reversed(r)
        u = inv[a[-1]]
    for i in r:
        if back:
            z[i] = mul(z[i],u)
        z[i-d:i] ^= mul(a[:-1], z[i])
        if not back:
            z[i] = mul(z[i], a[-1])


def divmod_register(a, b, undo):
    # Reversing the full triangular product yields [remainder, quotient].
    mul_full(a,b,not undo)


def partial(a,b,z,k,back,stats,depth=0):
    """z = 0^(d-k), v[:k], s. Forward writes a*s+b*v in place.
    b has nominal degree m >= d. Both coefficient rows return unchanged.
    The Python stack does not persist across calls, including the inverse.
    """
    d = len(a)-1
    m = len(b)-1
    L = len(z)-d
    assert 0 <= k <= d <= m and L >= k+m-d and a[-1].all()
    if not back:
        assert not z[:d-k].any()
    if k == 0:
        mul_full(a,z,back)
        if back:
            assert not z[:d].any()
        return
    divmod_register(a,b,False)
    quotient = b[d:]
    if not back:
        add_product(quotient,z[d-k:d],z[d:d+k+m-d])
    remdeg = d-1-br.first(b[:d][::-1])
    assert remdeg.min() >= 0
    for c, ids in groups(remdeg):
        # The degree is tested on this remainder and untested after the
        # two coefficient rows are restored. No degree tape crosses the cut.
        r = max(0,c+k-d)
        assert r < k and c < d
        if not back:
            stats['steps'] += len(ids)
            stats['drop_'+str(d-c)] += len(ids)
            stats['depth'] = max(stats['depth'],depth+1)
        A = a[:,ids]
        B = b[:c+1,ids]
        w = z[:,ids]
        if back:
            mul_full(A,w[r:],True)
        if r:
            # 0^(d-k),v,s0 -> 0^(c-r),s0,v under a fixed wire permutation.
            part = w[:d+r]
            if not back:
                part[c-r:] = np.roll(part[c-r:],r,axis=0)
            partial(B,A,part,r,back,stats,depth+1)
            if back:
                part[c-r:] = np.roll(part[c-r:],-r,axis=0)
        else:
            # c+k <= d. Position the low product in its own prefix,
            # then leave the remaining d-c-k words zero.
            if not back:
                w[:d] = np.roll(w[:d],-(d-c-k),axis=0)
            mul_full(B,w[:c+k],back)
            if back:
                w[:d] = np.roll(w[:d],d-c-k,axis=0)
        if not back:
            mul_full(A,w[r:],False)
        eq(A,a[:,ids])
        eq(B,b[:c+1,ids])
        assert (c-br.first(B[::-1])==c).all()
        z[:,ids] = w
    if back:
        add_product(quotient,z[d-k:d],z[d:d+k+m-d])
        assert not z[:d-k].any()
    divmod_register(a,b,True)


def odd_reduce(f, p, twist, back, stats):
    """f=q^(t+1)G, p=q^t D. Remove the unique redundant word in f.
    Preserve the missing multiplier by an exact formula using q units.
    """
    i = len(p)-1
    assert len(f) == i+2 and p[-1].all()
    if not back:
        f[i] = mul(f[i],inv[p[-1]])
        f[:i] ^= mul(p[:i],f[i])
    else:
        assert not f[i].any()
    # Observe only the other f coordinates. Omitting f_i is essential.
    ghost = f.copy()
    ghost[i] = 0
    a = br.splitq(ghost,twist+1)
    b = br.splitq(np.vstack((p,zeros(1,p.shape[1]))),twist+1)
    assert not a[:2*twist].any() and not b[:2*twist].any()
    a, b = a[2*twist:2*twist+2], b[2*twist:2*twist+2]
    first = b[0] != 0
    num = np.where(first,a[0],a[1])
    den = np.where(first,b[0],b[1])
    assert den.all()
    factor = mul(num, inv[den])
    eq(a,mul(b,factor))
    f[i] ^= factor
    if back:
        f[:i] ^= mul(p[:i],f[i])
        f[i] = mul(f[i],p[-1])
    else:
        assert not f[i].any()
        stats['odd_rows'] += len(first)
        stats['odd_second_coordinate'] += int((~first).sum())
        stats['odd_nonzero_removed'] += int((factor != 0).sum())


def transform(regs,h,budget,back,stats):
    """The entire live word register. At entry or after inverse, F,P,zeros.
    At cut L,U,tail. No D*, original companion or pivot oracle enters here.
    """
    assert len(regs) == 71+17-budget
    for pad, ids in groups(h):
        u, t, j = pad%2, (pad//2)%2, pad//4
        shift = 4*j
        n = 17-2*j
        k = min(n,budget)
        keep = n-k
        r = regs[:,ids]
        if not back:
            assert not r[71:].any()
            # Exact factors q^(2j) in both rows. Free 2*shift word slots.
            f,p = r[:36],r[36:71]
            prefix_split(f,2*j)
            prefix_split(p,2*j)
            assert not f[:shift].any() and not p[:shift].any()
            f,p = f[shift:],p[shift:]
            if not u:
                A,B,S,v = f[1::2],f[::2],p[::2],p[1::2]
            else:
                odd_reduce(f,p,t,False,stats)
                A,B = p[::2],np.vstack((p[1::2],f[-2:-1]))
                S,v = f[1::2],f[:-2:2]
            z = np.vstack((r[71:71+keep],v[:k],S))
            tail = v[k:]
        else:
            # Only h, the two evaluator arrays and a tail of fixed capacity.
            l,w,tail = r[:36],r[36:71],r[71:71+keep]
            assert not r[71+keep:].any()
            prefix_split(l,2*j)
            prefix_split(w,2*j,phi=True)
            assert not l[:shift].any() and not w[:shift].any()
            l,z = l[shift:],w[shift:]
            A = l[1::2]
            B = np.roll(l[::2],-u,axis=0)
        assert len(A)==len(B)==n+1 and len(z)==2*n+1
        assert A[-1].all() and (not u or not B[-1].any())
        snap = sha(np.vstack((A,B)))
        if back:
            add_product(B,tail,z[k:k+n+keep])
        partial(A,B,z,k,back,stats)
        assert snap == sha(np.vstack((A,B)))
        if not back:
            add_product(B,tail,z[k:k+n+keep])
            # Permute the rows. In odd parity the free B_n is the zero L_0.
            out = np.zeros_like(r)
            l,w = out[:36],out[36:71]
            l[shift+1::2] = A
            l[shift::2] = np.roll(B,u,axis=0)
            w[shift:] = z
            out[71:71+keep] = tail
            prefix_split(l,2*j,True)
            prefix_split(w,2*j,True,True)
            assert l[-1].all()
        else:
            assert not z[:keep].any()
            v = np.vstack((z[keep:n],tail))
            S = z[n:]
            out = np.zeros_like(r)
            f,p = out[:36],out[36:71]
            if not u:
                f[shift+1::2],f[shift::2] = A,B
                p[shift::2],p[shift+1::2] = S,v
            else:
                p[shift::2],p[shift+1::2] = A,B[:-1]
                f[shift+1::2],f[shift:-2:2],f[-2] = S,v,B[-1]
                odd_reduce(f[shift:],p[shift:],t,True,stats)
            prefix_split(f,2*j,True)
            prefix_split(p,2*j,True)
        regs[:,ids] = out


def sharp():
    # Coordinates of the ordinary monic locator pencil H*(X+t).
    fixed, t = ROOTS[:34], ROOTS[34:]
    H = locator(fixed[:,None])[:,0]
    h1 = H[1::2]
    Hp = horner(h1,sq(fixed))
    assert Hp.all()
    # Coefficients of H/(X+a) and the Lagrange representatives on the 34 roots.
    co = np.ones((34,34),Z)
    for i in range(32,-1,-1):
        co[i] = H[i+1] ^ mul(fixed,co[i+1])
    eq(mul(fixed,co[0]),np.full(34,H[0],Z))
    lag = mul(co,inv[Hp])
    rng = np.random.default_rng(190934)
    pos = np.flatnonzero(h1)[0]
    for _ in range(64):
        ell = rng.integers(0,4096,17,dtype=Z)
        ell[pos] ^= mul(np.bitwise_xor.reduce(mul(ell,h1)),inv[h1[pos]])
        assert not np.bitwise_xor.reduce(mul(ell,h1))
        weights = np.bitwise_xor.reduce(mul(ell[:,None],lag[1::2]),axis=0)
        if weights.all():
            break
    assert weights.all()
    residues = mul(weights,inv[Hp])
    num = np.bitwise_xor.reduce(mul(co,residues),axis=1)
    eq(horner(num,fixed),weights)
    x = np.vstack((np.tile(fixed[:,None],(1,len(t))),t))
    e = inv[mul(x,q(x))]
    raw = moments(x,e)
    tape,hist,m = ref.all_digits(raw)
    f,p = ref.balanced(tape)
    got,source,_,_,pads = ref.restore(f,p)
    eq(got,tape)
    eq(source,raw)
    assert (m==35).all() and not pads.any()
    eq(mul(f,inv[f[-1]]),locator(x))
    G = mul(p,f[-1])                   # explicitly normalized, NOT physical P
    U = br.prod(f,p)[1::2]
    assert (U[0]==1).all() and not U[1:].any()
    y = np.bitwise_xor.reduce(mul(ell[:,None],G[1::2]),axis=0)
    den = horner(H,t)
    assert den.all()
    eq(mul(y,den),horner(num,t))
    # A nonzero leading Lagrange coefficient characterizes degree 4060 exactly.
    # L=(t^4095+1)/H. At each of these 4061 points 1/L'=t H(t).
    top = int(np.bitwise_xor.reduce(mul(y,mul(t,den))))
    assert top != 0
    v = np.ones((68,34),Z)
    for i in range(1,34):
        v[:,i] = mul(v[:,i-1],t[:68])
    mat = np.hstack((v,mul(y[:68,None],v)))
    assert rank(mat)==68
    physical = physical_fibres(fixed,t[:68])
    return dict(fixed_roots=fixed.tolist(), free_t_count=len(t),
                H=H.tolist(), ell_on_odd_G=ell.tolist(), numerator=num.tolist(),
                residues=residues.tolist(), nonremovable_poles=len(fixed),
                numerator_degree=int(np.flatnonzero(num)[-1]),
                normalized_pencil_polynomial_degree=len(t)-1, leading_coefficient=top,
                no_rational_33_33_rank=68, physical_affine_test=physical,
                normalized_G_sha256=sha(G), U_is_one=True, reversal_errors=0,
                moments_sha256=sha(raw), active_block_histogram=jsondict(hist))


def rank_witness():
    # 35 disjoint 18-point tests suffice for any nonzero degree <35 direction.
    complement = np.arange(3328,3345,dtype=Z)
    db = (1 << np.arange(12,dtype=Z))
    db[:5] ^= 128
    assert bitrank(db[:,None])==12
    free = np.tile(complement[:,None],(1,205))
    for j in range(17):
        free[j,1+12*j:1+12*(j+1)] ^= db
    assert free.min() > 630 and not np.any(np.diff(np.sort(free,axis=0),axis=0)==0)
    base = np.arange(1,631,dtype=Z).reshape(35,18)
    rng = np.random.default_rng(190918)
    possible = np.unique(np.concatenate((base.ravel(),free.ravel())))
    for _ in range(128):
        g = rng.integers(0,4096,35,dtype=Z)
        if (horner(g,possible)>1).all():
            break
    assert (horner(g,possible)>1).all()
    direct = g.copy()
    direct[0] ^= 1
    digest = sha256()
    actual = sha256()
    incidences = 0
    physical = sha256()
    candidates = []
    for common in base:
        x = np.vstack((np.tile(common[:,None],(1,205)), free))
        D = locator(x)
        dy = horner(D[1::2],sq(x))
        assert dy.all()
        assert bitrank(dy[:18].T)==205
        assert rank(dy[:18])==18
        digest.update(blob(dy[:18]))
        candidates.append(x[:,np.r_[0,1:205:12]])
        for poly in (g,direct):
            e = inv[mul(mul(x,q(x)),mul(dy,horner(poly,x)))]
            raw = moments(x,e)
            tf,ok = ref.extraction(raw)
            if ok.all():
                FP = ref.pair_word(tf)
                f,p = FP[:36],FP[36:]
            else:
                tf,_,_ = ref.all_digits(raw)
                f,p = ref.balanced(tf)
            eq(mul(f,inv[f[-1]]),D)
            eq(mul(p,f[-1]),np.broadcast_to(poly[:,None],p.shape))
            eq(horner(br.prod(f,p)[1::2],sq(x)),mul(dy,horner(poly,x)))
            actual.update(blob(raw))
            incidences += x.size
    # Extra physical (unscaled G) test for an arbitrary F-affine first layer.
    # Every family below uses a *fixed* physical locator after scaling moments.
    cases = np.hstack(candidates)
    count = 39
    for start in range(0,cases.shape[1],50):
        xs = cases[:,start:start+50]
        XX = np.repeat(xs,count,axis=1)
        raw = moments(XX,rng.integers(1,4096,XX.shape,dtype=Z))
        for _ in range(8):
            _,ok = ref.extraction(raw)
            if ok.all():
                break
            Xbad = XX[:,~ok]
            raw[:,~ok] = moments(Xbad,rng.integers(1,4096,Xbad.shape,dtype=Z))
        d,G = simple_pair(raw)
        raw = mul(raw,d[-1])
        D,P = simple_pair(raw)
        eq(D,locator(XX))
        eq(G,P)
        for pol in np.split(P,xs.shape[1],axis=1):
            assert rank(pol[:,1:] ^ pol[:,:1])==35
        physical.update(blob(raw))
    return dict(common_sets=35, shared_roots_each=18,
                parameter_vectors_each=205, binary_dimension=205, F_dimension=18,
                normalized_pairs=35*205, normalized_incidents=incidences,
                normalized_input_sha256=actual.hexdigest(), derivatives_sha256=digest.hexdigest(),
                physical_reextracted_rows=cases.shape[1]*count, physical_distinct_D=cases.shape[1],
                physical_G_affine_rank_each=35, physical_input_sha256=physical.hexdigest(),
                physical_affine_scope='Fixed F-linear input directions, fixed readout, F-affine in G at each D',
                retained_lower_bound_bits_binary_normalized=204,
                retained_lower_bound_words_field_affine_physical=17)



def inverse_recode():
    # Same locator, change only the constant direction of the normalized G.
    # The differential of a reciprocal has FULL affine binary span even
    # when both arguments are restricted to be nonzero.
    values = ROOTS[1:]
    delta = inv[values] ^ inv[values^1]
    anchor = delta[0]
    chosen = []
    basis = []
    for z,b in zip(values,delta):
        if bitrank(np.array(basis+[int(b^anchor)],Z)[:,None]) > len(basis):
            chosen.append(int(z))
            basis.append(int(b^anchor))
            if len(basis) == 12:
                break
    assert len(basis)==12 and bitrank((delta^anchor)[:,None])==12
    x = np.tile(ROOTS[:35,None],(1,421))
    Gval = np.full(x.shape,2,dtype=Z)
    for i in range(35):
        Gval[i,1+12*i:1+12*(i+1)] = chosen
    D = locator(x)
    der = horner(D[1::2],sq(x))
    inputs = sha256()
    pol,readout,blocks = [],[],Counter()
    for b in (0,1):
        wanted = Gval^b
        e = inv[mul(mul(x,q(x)),mul(der,wanted))]
        raw = moments(x,e)
        tape,hist,m = ref.all_digits(raw)
        f,p = ref.balanced(tape)
        tape2,source,_,_,pads = ref.restore(f,p)
        eq(tape,tape2)
        eq(raw,source)
        assert not pads.any() and (m==35).all()
        eq(mul(f,inv[f[-1]]),D)
        g = mul(p,f[-1])
        eq(horner(g,x),wanted)
        pol.append(g)
        u = horner(br.prod(f,p)[1::2],sq(x))
        eq(u,mul(der,wanted))
        readout.append(inv[u])
        inputs.update(blob(raw))
        blocks.update(hist)
    step = pol[0]^pol[1]
    assert (step[0]==1).all() and not step[1:].any()
    shifts = readout[0]^readout[1]
    diff = shifts[:,1:]^shifts[:,0:1]
    assert bitrank(diff.T)==420
    assert rank(diff)==35
    return dict(normalized_inputs=842, support=ROOTS[:35].tolist(),
                direction='G -> G+1', scalar_tests=len(values), scalar_affine_bits=12,
                normalized_evaluation_directions=chosen, binary_rank=420, field_rank=35,
                first_difference_sha256=sha(shifts), moments_sha256=inputs.hexdigest(),
                active_blocks=jsondict(blocks), failed_reversals=0,
                restriction='A fixed last bit changes only one main bit plus auxiliaries; fixed binary-linear readout of 1/U, normalized G only',
                extra_bits_under_that_restriction=419)


def fixtures():
    # R10 regeneration, following dense_scan.reference in exactly the same
    # order. labels/errors stay outside the transformation and the inverse.
    data = ref.data6()
    for name in ('historical','directed'):
        yield name, data[ref.COHORTS[name]][:,:70].T.astype(Z),None
    test = ref.read(LAB/'free_width_arch_13'/'receipts'/'distribution.json')['VERIFIED']['examples']
    fresh = np.hstack([moments(np.array(s['roots'],Z)[:,None],
                               np.array(s['amplitudes'],Z)[:,None]) for s in test])
    yield 'directed_extra', fresh, None
    synth = odd.special().T
    # Include width 0, all 35th roots of 1, an odd case with a second
    # remainder coordinate and all possible odd blocks from both ends.
    x = ROOTS.copy()
    power = x.copy()
    for _ in range(34):
        power = mul(power,x)
    roots = x[power==1][:,None]
    assert len(roots)==35
    ex = moments(roots,np.arange(1,36,dtype=Z)[:,None])
    small = moments(np.array([[1],[C]],Z),np.array([[2],[5]],Z))
    yield 'synthetic',np.hstack((synth,zeros(70,1),ex,small)),None
    weight = data[ref.COHORTS['weighted']]
    gen = np.random.default_rng(0x76D310)
    hist = np.bincount(gen.choice(36,size=102400,p=sampler.weights()),minlength=36)
    pos = 0
    for degree,total in enumerate(hist):
        for start in range(0,int(total),4096):
            size = min(4096,int(total)-start)
            labels = powers[np.stack([gen.choice(4095,size=degree,replace=False) for _ in range(size)]).T]
            values = gen.integers(1,4096,(degree,size),dtype=Z)
            raw = weight[pos:pos+size,:70].T.astype(Z)
            eq(raw,moments(labels,values))
            yield 'weighted',raw,(labels,values)
            pos += size
    assert pos==102400


def all_cases():
    records = {}
    counters = {k:Counter() for k in KTEST}
    hashes = {}
    rng = np.random.default_rng(0x160D91)
    masks = np.r_[np.int32(0),rng.permutation(ROOTS)]
    tr = ref.trace_masks()[1]
    frames = Counter()
    for name,raw,oracle in fixtures():
        if name not in records:
            records[name] = Counter()
            hashes[name] = {key:sha256() for key in ('moments','return','F_P','L_U','padding','tape')}
            for k in KTEST:
                hashes[name]['state_'+str(k)] = sha256()
        stat, stamp = records[name],hashes[name]
        n = raw.shape[1]
        if oracle is None:
            tape,hist,m = ref.all_digits(raw)
            f,p = ref.balanced(tape)
            simple, ok = ref.extraction(raw)
            eq(tape[:,ok],simple[:,ok])
            stat['odd_jump_rows'] += int((~ok).sum())
        else:
            tape,ok = ref.extraction(raw)
            assert ok.all()
            fp = ref.pair_word(tape)
            f,p = fp[:36],fp[36:]
            m = np.full(n,len(oracle[0]),Z)
        h = padding(f,p)
        eq(h,35-m)
        frames.update(map(int,h))
        w = br.prod(f,p)[1::2]
        l = f.copy()
        sw = h%2==1
        l[0,sw] = 0
        l[1:,sw] = p[:,sw]
        assert l[-1].all()
        fp = np.vstack((f,p))
        for k in (range(18) if name=='synthetic' else KTEST):
            reg = np.vstack((fp,zeros(17-k,n)))
            count = counters.get(k, Counter())
            transform(reg,h,k,False,count)
            eq(reg[:36],l)
            eq(reg[36:71],w)
            if k in KTEST:
                stamp['state_'+str(k)].update(blob(reg))
            # The inverse is computed afresh, with only the integral cut.
            # No forward choices, tables of pivot degrees or initial data.
            out = reg.copy()
            transform(out,h,k,True,None)
            eq(out[:71],fp)
            assert not out[71:].any()
        tape2,source,D,A,hh = ref.restore(out[:36],out[36:71])
        eq(hh,h)
        eq(tape2,tape)
        eq(source,raw)
        # All cohorts: polynomial relation modulo the *unpadded* locator.
        # D,A are R13 X^h-padded, reconstructed after the inverse.
        left = zeros(69,n)
        left[::2] = w
        left = br.prod(br.timesq(left),A)
        deriv = zeros(35,n)
        deriv[::2] = D[1::2]
        left[:105] ^= br.timesq(deriv,35)
        for size,ids in groups(h):
            unpadded = D[size:,ids]
            core = br.timesq(unpadded,size//2)
            eq(l[size%2:,ids],core)
            if size < 35:
                assert not ref.rem(left[:,ids],unpadded).any()
        stat['rows'] += n
        stat['incidences'] += int(m.sum())
        stat['word_roundtrips'] += n*(18 if name=='synthetic' else len(KTEST))
        for key,a in [('moments',raw),('return',source),('F_P',fp),
                      ('L_U',np.vstack((l,w))),('padding',h[None,:]),('tape',tape)]:
            stamp[key].update(blob(a))
        if oracle is not None:
            x,e = oracle
            assert not horner(l,x).any()
            # L has degree 35 with h known padding factors and m distinct
            # witnessed roots. No off-support nonzero root remains.
            z = mul(mul(x,q(x)),horner(w,sq(x)))
            eq(mul(z,e),np.ones_like(x))
            recovered = inv[z]
            eq(recovered,e)
            actual = tr[mul(masks[x],recovered)]
            eq(actual,tr[mul(masks[x],e)])
            stat['weighted_negative_trace_bits'] += int(actual.sum())
            stat['weighted_regenerated_values'] += x.size
            for key, block in (('roots',x),('amplitudes',e),('reciprocal',z),
                               ('trace_bits',actual)):
                stamp.setdefault(key,sha256()).update(blob(block))
        if name != 'weighted' or stat['rows']//20000 != (stat['rows']-n)//20000:
            print('ROUNDTRIPS',name,dict(stat),flush=True)
    assert records['weighted']['rows']==102400
    assert records['weighted']['weighted_regenerated_values']==3178965
    assert records['directed']['rows']==664 and records['directed']['odd_jump_rows']==134
    assert records['historical']['rows']==14 and set(frames)==set(range(36))
    for k in counters:
        assert counters[k]['depth']==k and counters[k]['drop_17']>0
        assert counters[k]['odd_second_coordinate']>0
    out = {}
    for name in records:
        digests={key:v.hexdigest() for key,v in hashes[name].items()}
        assert digests['moments']==digests['return']
        out[name]=dict(counts=jsondict(records[name]),sha256=digests)
    return dict(cohorts=out, padding_histogram=jsondict(frames),
                forward_diagnostics={str(k):jsondict(counters[k]) for k in KTEST},
                all_budgets_on_synthetic=list(range(18)), errors=0)


def regular(k):
    # Diagnostic for the specified straight-line h=0/unit-drop path only.
    # No HMR or selection credit. Charge full multiply-adds by interpolation.
    def triangle(n):
        return 0 if n<2 else n-1+triangle(n//2)+triangle(n-n//2)
    def dense(d,length):
        if not length:
            return 0
        # Low part by interpolation or direct multiply, upper triangle by
        # R09 transposed middle products. Include the length diagonal scales.
        return length+min(d*length,(d+length-1 if d else 0)+triangle(length))
    def body(a,m,L,k):
        if not k:
            return dense(a,L)
        b,kk = a-1,k-1
        coef = 2*dense(a,m-a+1)
        shear = m-a+k
        top = dense(a,L-kk)
        low = body(b,a,k,kk) if kk else dense(b,k)
        return coef+shear+top+low
    products = body(17,17,18,k) + (34-k if k<17 else 0)
    return dict(eliminated=k, retained_words=17-k,
                data_words=71+17-k, counted_padding_bits=6,
                cut_bits=12*(71+17-k)+6, one_flag_per_level_max=k,
                word_data_control_bits=12*(71+17-k)+6+k,
                conditional_scan_bits_if_27_scratch=12*(71+17-k)+6+27,
                regular_products_each_way=products, regular_42T_both_excluding_inverses=2*42*products)


def save(file, value):
    (HERE/file).write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,
                                     sort_keys=True,indent=2)+'\n',encoding='utf-8')


def main():
    print('START fixed DQI companion',flush=True)
    deg = sharp()
    print('PENCIL',deg['numerator_degree'],deg['leading_coefficient'],flush=True)
    tri = rank_witness()
    print('TRIANGULAR',tri,flush=True)
    recode = inverse_recode()
    print('RECODE',recode,flush=True)
    cases = all_cases()
    profiles = [regular(k) for k in (0,1,5,9,13,16,17)]
    verified = dict(spdx='Apache-2.0', owner='max_companion',
        code_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
        level='Register-word simulation. No measured gates or score.',
        trial=cases, degree_witness=deg, triangular_witness=tri, inverse_recode=recode,
        port='R16 F[36],P[35],h[6 bits],17-k zero words <-> L[36],U[35],h,17-k tail words',
        tested_budgets=list(KTEST), contract='r*q(r)*U(r^2)*error(r)=1 on nonzero roots of L',
        retained_pivot_history_at_cut=0, measured_registers_in_word_algorithm=0)
    projected = dict(build=False,net_saving=None,new_score=None,
        peak_Q=None,full_T=None, regular_paths=profiles,
        model='h=0, every Euclidean drop one, 42 per evaluated product including diagonal. No inverse/control/selection costs in this diagnostic.',
        missing=['finite gate scheduling, field scratch, coherent branch cost and phase accounting',
                 'moment-to-tape preparation and odd-block gates',
                 'integration of 4095-point readout, classical control and qualification'])
    hand = dict(spdx='Apache-2.0', owner='max_companion', status='VERIFIED_WORDS_ONLY',
        program='check.py',receipt='receipt.json',report='REPORT.md',
        build=False,net_saving=None,new_score=None,peak_Q=None,full_T=None,
        entry='transform(regs,h,k,back,stats) with R16 F,P under an externally held 6-bit h',
        weighted=102400,directed=664,historical=14,weighted_roots=3178965,
        k9_cut_words=79,k17_cut_words=71,full_cut_including_h_bits=858,
        claim='Variable-depth partial Euclid; k=17 still has a full modular solve on return. No free erasure. No measured width or T saving.',
        physical_affine_lower_bound_retained_words=17,
        normalized_binary_lower_bound_retained_bits=204,
        inverse_recoding_normalized_fixed_bit_lower_bound=419,
        pencil_exact_rational_max_degree=34, polynomial_degree=4060,
        missing=projected['missing'])
    save('receipt.json',dict(VERIFIED=verified,PROJECTED=projected))
    save('handoff.json',hand)
    print('VERIFIED',cases['forward_diagnostics'],profiles,flush=True)


if __name__ == '__main__':
    main()
