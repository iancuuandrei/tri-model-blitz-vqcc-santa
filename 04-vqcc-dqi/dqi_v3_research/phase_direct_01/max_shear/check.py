# SPDX-License-Identifier: Apache-2.0
r"""Phase-preserving shears for the fixed public #76 DQI error-correction pair.
From max_shear only: python -I -B ..\guard.py check.py (CPU prefix in BRIEF).
Loads local pure functions, never calls a previous main. No circuit output.
"""
from pathlib import Path
from collections import Counter
import hashlib, sys, json, math
import numpy as np

HERE = Path(__file__).resolve().parent
PHASE = HERE.parent
LAB = PHASE.parent
assert HERE == Path.cwd() and sys.flags.isolated and sys.flags.dont_write_bytecode
sys.path.insert(0, str(PHASE / 'chair'))
import open35 as A
from open35 import P, F, mul, sq, iv, zeros, sha, canon, eq, frob, divide, prod, read, digest
Z = F.Z
red = np.bitwise_xor.reduce
TRACE = np.array([P.gf_trace12(i) for i in range(4096)], np.uint8)
END = 4026
H = 128
B = END // H + 1
assert B == 32
CHAIR = {k: read(PHASE / 'receipts' / (k+'.json'))['VERIFIED']
         for k in ('domain','opening','frontier','series','grouped')}

def monic(a):
    ids = np.flatnonzero(a)
    if not len(ids):
        return zeros(0)
    return mul(a[:ids[-1]+1], iv[a[ids[-1]]])

def divrem(a,b):
    # monic b, ascending order
    assert b[-1] == 1
    k = len(b)-1
    y = a.copy()
    for i in range(len(y)-1,k-1,-1):
        if y[i]:
            y[i-k:i] ^= mul(y[i],b[:-1])
    return y[k:], y[:k]

def gcd(a,b):
    x,y = monic(a), monic(b)
    while len(y):
        x,y = y,monic(divrem(x,y)[1])
    return x

def conv(a,b):
    if len(a)>len(b):
        a,b = b,a
    c = zeros(len(a)+len(b)-1)
    for i in np.flatnonzero(a):
        c[i:i+len(b)] ^= mul(a[i],b)
    return c


# Independent amplitudes only for verification. The phase functions below
# take (d,n) and public coefficients, never any oracle information.

def degree(a):
    return np.where(a!=0,np.arange(len(a))[:,None],-1).max(axis=0)

def coefficient_form(mu):
    x = np.arange(1,4096,dtype=Z)
    ux = np.array(P.build_76_tables()['U_eval'],Z)[x]
    z = mul(mu[1:],iv[mul(x,ux)])
    out = zeros(4095)
    for i in range(len(out)):
        out[i] = red(z)
        z = mul(z,iv[x])
    return out

def from_moments(s):
    # Test-only Berlekamp-Massey oracle, adapted from max_cartier (Apache-2.0).
    # In ascending X, recover P(X)/A(X) and residues x*e.
    a,b = zeros(71),zeros(71)
    a[0]=b[0]=1
    m, shift, previous = 0,1,1
    for i,x in enumerate(s):
        delta = x ^ red(mul(a[1:m+1],s[i-m:i][::-1]))
        if delta:
            old = a.copy()
            a[shift:] ^= mul(b[:-shift],mul(delta,iv[previous]))
            if 2*m<=i:
                m, b, previous, shift = i+1-m,old,delta,0
        shift += 1
    assert m<=35 and a[m] and not a[m+1:].any()
    if not m:
        assert not s.any()
        return zeros(0),zeros(0)
    den = a[:m+1][::-1]
    roots = np.flatnonzero(A.eval_poly(den,np.arange(4096,dtype=Z))==0).astype(Z)
    assert len(roots)==m and roots.all()
    num = np.array([red(mul(den[k+1:],s[:m-k])) for k in range(m)],Z)
    e = mul(A.eval_poly(num,roots),iv[mul(roots,A.eval_poly(den[1::2],sq[roots]))])
    assert e.all()
    return roots,e

def check_pair(d,n,x,e):
    w = mul(x,np.array(P.build_76_tables()['U_eval'],Z)[x])
    a,b = A.rational(x,mul(e,w))
    r,fac = A.rem(d,a)
    proper = ~r.any(axis=0) & (~(prod(b,fac)^n).any(axis=0)) & d.any(axis=0)
    return proper,proper & (d[-1]!=0)
def public():
    c,lam,mu,wu = A.masks()
    p,r = A.opened(c)
    assert sha(c) == CHAIR['domain']['mask_sha']
    assert sha(p) == CHAIR['opening']['opening_sha']
    assert sha(r) == CHAIR['opening']['effective_sha']
    assert sha(mu) == CHAIR['domain']['public_weight_sha']
    # Also include the arbitrary all-nonzero functionals used in max_cartier.
    rng = np.random.default_rng(76350816)
    arbitrary = np.pad(rng.integers(1,4096,4095,dtype=np.int32),(1,0))
    c2 = coefficient_form(arbitrary)[:4095].astype(Z)
    p2,r2 = A.opened(c2)
    roots = np.arange(1,36,dtype=Z)
    rd = conv(split_poly(roots),np.pad(r[37:],(2,0)))
    assert not A.eval_poly(rd,roots).any() and rd[-1] != 0 and not rd[:2].any()
    single = zeros(END+1)
    single[-1] = 1
    short = zeros(END+1)
    short[2] = 1
    masks = [('chair',p,r,mu),('independent',p2,r2,arbitrary.astype(Z))]
    allx = np.arange(4096,dtype=Z)
    for name,y in [('split',rd),('last',single),('first',short),('zero',zeros(END+1))]:
        a,b = A.opened(np.pad(y,(0,4095-len(y))))
        eq(b,y)
        assert not a.any()
        masks.append((name,a,b,mul(wu,A.eval_poly(y,allx))))
    for name,opening,effective,raw in masks:
        eq(raw,mul(allx,A.eval_poly(opening,allx)) ^ mul(wu,A.eval_poly(effective,allx)))
    return masks

def split_rows():
    roots = np.arange(1,36,dtype=Z)
    rng = np.random.default_rng(350035)
    e = rng.integers(1,4096,(35,64),dtype=np.int32)
    return np.broadcast_to(roots[:,None],e.shape).astype(np.int32),e

def batches(tape):
    for pos,k,x,e,S in A.arrays(False):
        yield 'weighted',np.arange(pos,pos+len(S)),x,e
    for label,lo,hi in [('historical',102400,102414),('directed',102414,103078)]:
        split = {}
        for j in range(lo,hi):
            x,e = from_moments(tape[j,:70])
            split.setdefault(len(x),[]).append((j,x,e))
        for k in sorted(split):
            ids,xx,ee = zip(*split[k])
            yield label,np.array(ids),np.stack(xx,axis=1),np.stack(ee,axis=1)
    x,e = split_rows()
    yield 'split35',np.arange(x.shape[1]),x,e

def subset(masks):
    tape = np.load(LAB/'free_width_arch_06/tmp/tape.npy',allow_pickle=False,mmap_mode='r')
    assert tape.shape == (103078,141)
    selected,stats = {},{}
    counts = {}
    seen = set()
    weighted = hashlib.sha256()
    for name,idx,x,e in batches(tape):
        oracle = P.moments_batch(x.astype(np.int32),e.astype(np.int32)).T
        s = oracle.T if name=='split35' else tape[idx,:70]
        eq(s.T,oracle)
        reasons,D,N,_,_ = P.run_76_batch(s.T.astype(np.int32))
        q = stats.setdefault(name,Counter())
        q['seen'] += len(idx)
        q['accepted'] += reasons.count('')
        q.update(v for v in reasons if v)
        ok = np.flatnonzero([not v for v in reasons])
        bad = np.flatnonzero([bool(v) for v in reasons])
        for sl,tag in [(ok,'accepted'),(bad,'rejected')]:
            degs = counts.setdefault(name,{}).setdefault(tag,dict(D=Counter(),N=Counter()))
            for poly,arr in [('D',D),('N',N)]:
                degs[poly].update(str(int(i)) for i in degree(arr[:,sl]))
            if len(sl):
                proper,regular = check_pair(D[:,sl],N[:,sl],x[:,sl],e[:,sl])
                q[tag+'_oracle_identity'] += int(proper.sum())
                q[tag+'_zero_D0'] += int((D[0,sl]==0).sum())
                q[tag+'_zero_D35'] += int((D[-1,sl]==0).sum())
                if tag=='accepted':
                    assert regular.all()
        if name == 'weighted':
            weighted.update(canon(red(mul(masks[0][3][x],e),axis=0)))
            if len(x) in seen:
                continue
            seen.add(len(x))
            ok = ok[:5]
        if not len(ok):
            continue
        targets = []
        for _,p,r,mu in masks:
            expected = red(mul(mu[x[:,ok]],e[:,ok]),axis=0)
            opened = red(mul(p[:,None],s[ok].T),axis=0)
            targets.append(expected ^ opened)
        rows = np.vstack((D[::-1,ok],N[::-1,ok],np.array(targets))).astype(Z)
        selected.setdefault(name,[]).append(rows)
    assert weighted.hexdigest() == CHAIR['domain']['dot_sha']
    for name,q in stats.items():
        if name in CHAIR['grouped']['groups']:
            hit = CHAIR['grouped']['groups'][name]
            assert [q['seen'],q['accepted'],q['accepted_zero_D0']] == [hit['seen'],hit['admitted'],hit['zero_D0']]
        else:
            assert q['accepted']==q['seen']==64
        stats[name] = dict(counts=dict(q),degrees=counts[name])
        selected[name] = np.hstack(selected[name])
        stats[name]['selected'] = selected[name].shape[1]
    assert sha(selected['weighted'][71])==CHAIR['opening']['target_sha']
    rng = np.random.default_rng(3500128)
    formal = rng.integers(0,4096,(71,256),dtype=Z)
    formal[0] = rng.integers(1,4096,256,dtype=Z)
    formal[1:,:4] = 0
    formal[1,1] = 1
    formal[35,2] = 1
    formal[36,2] = 1
    formal[35,3] = 2
    formal[-1,3] = 1
    selected['formal'] = formal
    print('VERIFIED original chart and samples', {k:v.shape[1] for k,v in selected.items()}, flush=True)
    return selected,stats


def no_fibre(r):
    # Certificate obtained by a distinct-degree scan, only for this public mask.
    # Verify a divisor of degree 32, then the absence of small factors outside it.
    f = np.array([0,0,1],Z)
    for p in ([332,3002,1], [2367,1031,1329,1164,4016,2106,649,1],
              [712,561,3641,1341,1248,2888,3144,3588,3667,3808,1],
              [2572,567,3301,2175,2685,2120,93,3003,71,1088,215,1]):
        f = conv(f,np.array(p,Z))
    g, rem = divrem(monic(r), f)
    assert not rem.any() and len(f) == 33 and g[-1] == 1
    eq(conv(f,g), monic(r))
    n = len(g)-1
    assert n == END-32 and n%2 == 0
    # Row j is X^(n+2*j) mod g. Multiply by X twice to get its successor.
    tab = zeros(n//2,n)
    v = g[:-1].copy()
    for j in range(len(tab)):
        tab[j] = F.LOG[v]
        for _ in range(2):
            c = v[-1]
            v[1:] = v[:-1]
            v[0] = 0
            v ^= mul(g[:-1], c)
    y = zeros(n)
    y[1] = 1
    degs, fingerprints = [], []
    for k in range(1,36):
        for _ in range(12):
            ys = sq[y]
            z = zeros(n)
            z[::2] = ys[:n//2]
            logs = F.LOG[ys[n//2:]]
            for offset in range(0,len(tab),64):
                group = slice(offset,offset+64)
                z ^= red(F.EXP[tab[group] + logs[group,None]],axis=0)
            if k == 1:
                raw = zeros(2*n-1)
                raw[::2] = ys
                eq(divrem(raw,g)[1], z)
            y = z
        fingerprints.append(sha(y))
        t = y.copy()
        t[1] ^= 1
        degs.append(len(gcd(g,t))-1)
    assert degs == [0]*35
    return dict(small_divisor=f.tolist(), quotient_degree=n, quotient_sha=sha(g),
                q_powers_mod_quotient=fingerprints, gcd_degrees=degs, degree35_factor=False)


def grade_bound(t,excess):
    """Certificate for shifts with Frobenius carry, including reductions mod X^4096-X.

    Rows are low monomials with one occurrence at each position 0..t-1.
    For the high part select only d_1^(h*alpha). In H_s^h the exponent of
    d_l is h*beta with l*beta <= b-1. A wrap to 0 is impossible; every
    other wrap in a single variable costs more than 'excess' extra digits.
    Consequently only unwrapped shifts of weight <= excess can contribute.
    """
    h = 1<<t
    b = 4096//h
    assert b == END//h+1
    mins = [1<<max(excess+1-k,0) for k in range(t)]
    reachable = 1
    for k,i0 in enumerate(mins):
        v = 0
        for i in range(i0,36):
            v |= reachable << (i<<k)
        reachable = v
    lo = sum(m<<i for i,m in enumerate(mins))
    hi = 35*(h-1)
    assert reachable == ((1<<(hi+1))-(1<<lo))
    costs = Counter()
    for l in range(1,36):
        for u in range(h):
            if any(u&(1<<k) and l<start for k,start in enumerate(mins)):
                continue
            for alpha in (range(b) if l==1 else (0,)):
                target = u+h*alpha
                if not target:
                    continue
                for beta in range(1,(b-1)//l+1):
                    exp = target+4095-h*beta
                    if 0<=exp<4096:
                        cost = exp.bit_count()-u.bit_count()
                        assert cost>excess
                        costs[cost]+=1
    # In the extract indexed by (a,alpha), the highest nonzero R supplies a
    # triangular pivot at j = END - a - alpha*h. Use only reachable rows.
    piv = [h*s+a for s in range(b) for a in range(35) if lo<=END-h*s-a<=hi]
    shifts_used = [i for i in range(b) if i.bit_count()<=excess]
    floor = (len(piv)+len(shifts_used)-1)//len(shifts_used)
    if excess==0:
        assert floor==35*(b-1)
        # Z_{b-1} uses only j<=h-70, even its product with one d^h
        # has binary degree <=t in the monic chart.
        max_tail = max(k for k in range(t) if (1<<k)-1<=END-h*(b-1))
        assert max_tail+1<=t
    return dict(h=h,degree_cap=t+excess,low_min_indices=mins,reachable=[lo,hi],
                wrap_penalties={str(i):n for i,n in sorted(costs.items())},
                shifts=shifts_used, triangular_rank=len(piv), rank_floor=floor,
                sharp_without_reversibility=(excess==0))

def polynomial_obstruction():
    # WU=C and UV=I are polynomial identities if interpolation in each
    # coordinate is valid. The obstruction for C V[:,0] = 1 needs only
    # the inverse column, even if the forward path is arbitrary.
    result = []
    for t in range(7,11):
        h = 1<<t
        b = 4096//h
        wbound = [h*((b-1)//i) for i in range(1,36)]
        result.append(dict(h=h, forward_bounds_if_unimodular=[4095-u for u in wbound],
                           total_ordered_degree=h-1,
                           WU_max_degree=max(wbound)+h-1))
        assert max(wbound)+h-1 == 4095
    return dict(forward=result, inverse_column_max_degrees_for_contradiction=[
        [4095-(END-a)//i for i in range(1,36)] for a in range(35)],
        condition='All monic D, all n, F-linear data, field functional. '
                  'If each coordinate stays in the indicated bound, a right inverse would extend to an impossible polynomial identity.')


def shifts(t, subset, left):
    # Achievable partial sums with bit 0 assigned to a coefficient of index >=2.
    h = 1<<t
    values = (1<<35)-1 if left else sum(1<<j for j in range(0,END+1,h))
    for k in range(t):
        if (subset>>k)&1:
            v = 0
            for i in range(2 if not k else 1,36):
                v |= values << (i<<k)
            values = v
    v = (values & ((1<<(END+1))-1)).to_bytes((END+8)//8,'little')
    return np.flatnonzero(np.unpackbits(np.frombuffer(v,dtype=np.uint8),bitorder='little'))

def rank_square(a):
    assert len(a) == a.shape[1]
    a = a.copy()
    d = 1
    for i in range(len(a)):
        z = np.flatnonzero(a[i:,i])
        if not len(z):
            return 0
        j = i+int(z[0])
        if i!=j:
            a[[i,j]] = a[[j,i]]
        d = int(mul(d,a[i,i]))
        row = mul(a[i,i+1:],iv[a[i,i]])
        a[i+1:,i+1:] ^= mul(a[i+1:,i:i+1],row)
    return d

def ordered(t, masks):
    # Exact minimum profile if one ordering attains the lower bound at every cut.
    h = 1<<t
    wanted, counts, proofs = [], Counter(), []
    def grid(sub):
        a,b = shifts(t,sub,True), shifts(t,h-1-sub,False)
        return a[a+b[0]<=END],b[b+a[0]<=END]
    for k in range(t+1):
        a,b = grid((1<<k)-1)
        wanted.append(min(len(a),len(b)))
    for sub in range(h):
        k = sub.bit_count()
        size = wanted[k]
        a,b = grid(sub)
        assert min(len(a),len(b))>=size
        anti = np.intersect1d(a,END-b,assume_unique=True)
        if len(anti)>=size:
            counts['anti']+=1
            continue
        coords = a[:size,None]+b[None,:size]
        dets = [rank_square(np.pad(r,(0,END))[coords]) for r in masks]
        assert all(dets), (t,k,sub,size,len(a),len(b),len(anti),dets)
        counts['elim']+=1
        proofs.append([sub,size,*dets])
    lower = [max(i,j) for i,j in zip(wanted,wanted[1:])]
    print('VERIFIED cascade',t,wanted,sum(lower),dict(counts),flush=True)
    return dict(t=t, h=h, ranks=wanted, products_by_layer=lower,
                ordered_product_floor=sum(lower), permutations=math.factorial(t),
                all_subsets=h, methods=dict(counts), leading_minor_determinants=proofs)



def split_poly(points):
    d = np.array([1],Z)
    for i in points:
        d = conv(d,np.array([i,1],Z))
    return d

def null_column(a):
    t = a.copy()
    i = 0
    piv = []
    for j in range(len(t)):
        k = np.flatnonzero(t[i:,j])
        if not len(k):
            continue
        ii = i+int(k[0])
        t[[i,ii]] = t[[ii,i]]
        t[i] = mul(t[i],iv[t[i,j]])
        v = t[:,j].copy()
        v[i]=0
        t ^= mul(v[:,None],t[i])
        i += 1
        piv.append(j)
    non = sorted(set(range(len(t)))-set(piv))
    assert non
    u = zeros(len(t))
    u[non[0]] = 1
    u[piv] = t[:i,non[0]]
    assert not red(mul(a,u),axis=1).any()
    return u, i

def singular_lanes(m):
    t = m.copy()
    size,_,lanes = t.shape
    valid = np.ones(lanes,dtype=bool)
    idx = np.arange(lanes)
    for j in range(size):
        k = j+np.argmax(t[j:,j,:]!=0,axis=0)
        p = t[k,j:,idx].T.copy()
        t[k,j:,idx] = t[j,j:,:].T
        valid &= (p[0]!=0)
        t[j+1:,j+1:] ^= mul(t[j+1:,j:j+1],mul(p[1:],iv[p[0]]))
    return np.flatnonzero(~valid)

def windows(r,base,y):
    # For D = (X+y) B(X), pull all seven powers of reversed B into R.
    # Sliding windows for multiplication by (1+yz)^127.
    f = r.copy()
    for t in range(7):
        a = zeros(len(f))
        for i,v in enumerate(frob(base,t)):
            k = i<<t
            if k<len(r):
                a[:len(f)-k] ^= mul(f[k:],v)
        f = a
    f = np.pad(f,(0,2*H))
    m = zeros(B,31,len(y))
    off = (H*np.arange(B))[:,None]
    for j in reversed(range(H)):
        m[:,30] = f[off+30+j] ^ mul(y,m[:,30])
    yh = frob(y,7)
    for a in range(29,-1,-1):
        m[:,a] = f[off+a] ^ mul(y,m[:,a+1]) ^ mul(yh,f[off+a+H])
    d = base[1:32,None] ^ mul(y,base[:31,None])
    m[:31] ^= mul(frob(d[::-1],7)[:,None,:],m[31])
    return m[:31]

def find_kernel(r):
    for start in range(1,20):
        roots = np.arange(start,start+34,dtype=Z)
        base = split_poly(roots)[::-1]
        y = np.setdiff1d(np.arange(1,4096,dtype=Z),roots)
        m = windows(r,base,y)
        bad = singular_lanes(m)
        print('VERIFIED fixed tails',start,len(bad),y[bad].tolist(),flush=True)
        if len(bad):
            j = int(bad[0])
            k,rank = null_column(m[:,:,j])
            return np.append(roots,y[j]),np.pad(k,(0,4)),rank
    raise AssertionError('no singular example')


def collision(r):
    roots,k,rank = find_kernel(r)
    q = split_poly(roots)
    d = q[::-1]
    check = A.jet(k[:,None],d[:,None],len(r),7)
    z = A.linear(A.active(r,H).T,check)[:,0]
    z ^= mul(frob(d[:32][::-1],7), z[-1])
    assert not z.any() and not k[31:].any()
    # Synthetic all-weight-35 oracle checks whether two original #76 outputs
    # actually collide, including the scale of D. No support enters the map.
    w = mul(roots,np.array(P.build_76_tables()['U_eval'],Z)[roots])
    slope = A.eval_poly(q[1::2],sq[roots])
    assert slope.all()
    delta = mul(A.eval_poly(k[::-1],roots),iv[mul(w,slope)])
    rng = np.random.default_rng(763531)
    coeff = np.arange(4096,dtype=Z)
    offset = rng.integers(1,4096,size=(35,1),dtype=Z)
    e = offset ^ mul(delta[:,None],coeff)
    accept = np.flatnonzero(e.all(axis=0))
    x = np.broadcast_to(roots[:,None],(35,len(accept)))
    s = P.moments_batch(x.astype(np.int32),e[:,accept].astype(np.int32))
    reasons,D,N,_,_ = P.run_76_batch(s.T.astype(np.int32))
    ok = np.flatnonzero([not label for label in reasons])
    print('passed',len(ok),len(accept),Counter(reasons),len(np.unique(D[-1,ok])),flush=True)
    eq(D[:,ok],mul(q[:,None],D[-1,ok]))
    u = mul(N[::-1,ok],iv[D[-1,ok]])
    same = u^mul(k[:,None],coeff[accept[ok]])
    assert not (same^same[:,:1]).any()
    vals,inds,counts = np.unique(D[-1,ok], return_index=True,return_counts=True)
    dup = vals[counts>=2]
    assert len(dup)>0

    # A direct basis computation, independent of the sliding-window search.
    L = np.eye(35,dtype=Z)
    basis = A.jet(L,d[:,None],len(r),7)
    zz = A.linear(A.active(r,H).T,basis)
    shift = frob(d[:B][::-1],7)
    y = (zz ^ mul(shift[:,None],zz[-1]))[:-1]
    eq(y[:,:31],windows(r,split_poly(roots[:-1])[::-1],roots[-1:])[:,:,0])
    eq(red(mul(y,k),axis=1),zeros(B-1))
    # On a raw (d,n) the first 31 outputs scale by d0^127 before
    # adding the null direction that leaves one copied n word at the top.
    def encode(raw,ind):
        normalized = F.lin(y,raw)
        t = mul(frob(D[-1,ok],7),iv[D[-1,ok]])
        top = mul(normalized,t) ^ mul(shift[:-1,None],raw[ind[0]])
        return np.vstack((top,raw[ind]))
    raw = N[::-1,ok].astype(Z)
    fixed = encode(raw,[31,32,33,34])
    rail = np.flatnonzero(D[-1,ok]==dup[np.argmax(counts[counts>=2])])
    assert len(rail) == max(counts)
    ii,jj = rail[:2]
    i,j = ok[ii],ok[jj]
    eq(D[:,i],D[:,j])
    assert (N[:,i]!=N[:,j]).any()
    print('VERIFIED collision',len(rail),D[-1,i],len(dup),flush=True)
    eq(fixed[:,rail],np.repeat(fixed[:,ii:ii+1],len(rail),axis=1))
    assert np.unique(raw[:,rail].T,axis=0).shape[0]==len(rail)
    # Check every collision in the 4096-element affine line, not just one pair.
    by_scale = np.argsort(D[-1,ok],kind='stable')
    equal = np.flatnonzero(np.diff(D[-1,ok][by_scale])==0)
    eq(fixed[:,by_scale[equal]],fixed[:,by_scale[equal+1]])
    m = np.vstack((y,L[31:]))
    assert rank_square(m)==0
    repaired = None
    for a0 in range(31):
        for a1 in range(31,35):
            ind = [a0 if a==a1 else a for a in range(31,35)]
            trial = np.vstack((y,L[ind]))
            det = rank_square(trial)
            if det:
                repaired = ind
                break
        if repaired:
            break
    assert repaired
    inverse = F.invmat(trial)
    eq(F.lin(inverse,trial),L)
    values = encode(raw,repaired)
    # Undo the null direction and d0 factor before applying the inverse.
    t = mul(frob(D[-1,ok],7),iv[D[-1,ok]])
    undo = values.copy()
    undo[:31] ^= mul(shift[:-1,None],undo[31])
    undo[:31] = mul(undo[:31],iv[t])
    eq(F.lin(inverse,undo),raw)
    assert np.unique(values[:,rail].T,axis=0).shape[0]==len(rail)
    w0 = frob(divide(np.ones_like(D[-1:,ok],dtype=Z),D[::-1,ok],B),7)
    def dot(v):
        return red(mul(v[:B],w0),axis=0)
    expected = red(mul(A.eval_poly(r,roots)[:,None],mul(e[:,accept[ok]],w[:,None])),axis=0)
    eq(dot(fixed),expected)
    eq(dot(values),expected)
    return dict(roots=roots.tolist(),kernel=k.tolist(),rank=rank,
                root_family='34 consecutive nonzero elements then all other nonzero choices',
                root_sets_checked=4061*(int(roots[0])), chosen_last=int(roots[-1]),
                amp_offset=offset[:,0].tolist(), amp_direction=delta.tolist(),
                weight_35_rows=len(accept), amplitude_zero_excluded=4096-len(accept),
                rejected=dict(Counter(v for v in reasons if v)), accepted=len(ok),
                distinct_D=len(vals), D_with_collisions=len(dup),
                largest_collision=len(rail), common_scale=int(D[-1,i]),
                line_coordinates=accept[ok[rail]].tolist(), D=D[:,i].tolist(),
                pair_moments=s[[i,j]].tolist(), pair_N=N[:,[i,j]].T.tolist(),
                equal_encoded_35=fixed[:,ii].tolist(), original_4=[31,32,33,34],
                local_repair_4=repaired, repair_det=det, inverse_failures=0,
                scope='One D up to scale, exact #76 raw inputs. Four fixed copied coordinates, spectators unavailable. Repair only for this family.')


def lift(weights,c,n):
    # All control data here come from the formal field functional c and W.
    # This is a word-level equivalence, not a cheap way of producing c.
    assert weights[0].all()
    z = n.copy()
    w = zeros(*n.shape)
    w[:len(weights)] = mul(weights,iv[weights[0]])
    q = mul(c,iv[weights[0]])
    nonzero = q.any(axis=0)
    missing = (~q[1:].any(axis=0)) & nonzero
    q[1,missing] ^= q[0,missing]
    rows = np.flatnonzero(nonzero)
    p = 1+np.argmax(q[1:,rows]!=0,axis=0)
    assert q[p,rows].all()
    a = mul(1^q[0,rows],iv[q[p,rows]])
    r = q[1:,rows] ^ w[1:,rows]
    z[0,missing] ^= z[1,missing]
    z[p,rows] ^= mul(a,z[0,rows])
    z[0,rows] ^= red(mul(r,z[1:,rows]),axis=0)
    def terminal(y):
        return red(mul(weights,y[:len(weights)]),axis=0)
    # A separate one-bit extension for the zero fibre. The bit must stay
    # live across the terminal. It is not part of the 889-Q clean input.
    zero = ~nonzero
    bit = TRACE[terminal(z)[zero]]
    eta = int(np.flatnonzero(TRACE)[0])
    direction = mul(eta,iv[weights[0,zero]])
    z[0,zero] ^= mul(direction,bit)
    value = terminal(z)
    expected = red(mul(c,n),axis=0)
    eq(value[nonzero],expected[nonzero])
    eq(TRACE[value],TRACE[expected])
    # Inverse (the zero-fibre ancilla is returned to zero as well).
    z[0,zero] ^= mul(direction,bit)
    assert not (bit ^ TRACE[terminal(z)[zero]]).any()
    z[0,rows] ^= red(mul(r,z[1:,rows]),axis=0)
    z[p,rows] ^= mul(a,z[0,rows])
    z[0,missing] ^= z[1,missing]
    eq(z,n)
    return dict(pivots=len(rows), initial_xor=int(missing.sum()), zero=len(bit),
                extra_bit_ones=int(bit.sum()), zero_fibre_nonzero_field=int((value[zero]!=0).sum()))

def lift_edges():
    r = np.random.default_rng(763535)
    n = r.integers(0,4096,(35,4096),dtype=Z)
    w = r.integers(0,4096,(32,4096),dtype=Z)
    w[0] = r.integers(1,4096,4096,dtype=Z)
    c = zeros(35,4096)
    c[0] = np.arange(4096,dtype=Z)
    d = lift(w,c,n)
    assert d['zero']==1 and d['initial_xor']==4095
    i = np.arange(4096)
    c[1+i%34,i] = w[0]
    un = lift(w,c,n)
    assert un['zero']==un['initial_xor']==0
    return dict(single_component=d,all_pivot_positions=un,failed_values_or_returns=0)

def functional(ser,r):
    # Coefficients of n_a from ordinary 4027-term division, no support.
    y = zeros(35,ser.shape[1])
    for a in range(35):
        y[a] = red(mul(ser[:len(r)-a],r[a:,None]),axis=0)
    return y

def verify(masks,selected):
    checks = {}
    for name,p,r,mu in masks:
        checks[name] = dict(open_sha=sha(p), R_sha=sha(r), public_mask_sha=sha(mu),
                            R_degree=int(np.max(np.flatnonzero(r),initial=-1)),
                            active=int((mu[1:]!=0).sum()), per_input={})
    for label,rows in selected.items():
        d,n = rows[:36],rows[36:71]
        assert d[0].all()
        ser = divide(np.ones_like(d[:1]),d,END+1)
        coeffs = [functional(ser,r) for name,p,r,mu in masks]
        for j,(name,p,r,mu) in enumerate(masks):
            c = coeffs[j]
            phi = red(mul(c,n),axis=0)
            if label!='formal':
                eq(phi,rows[71+j])
            if name=='chair':
                assert c.any(axis=0).all()
            if name=='zero' or (name=='split' and label=='split35'):
                assert not c.any()
            checks[name]['per_input'][label] = dict(rows=n.shape[1], C_sha=sha(c),
                phi_sha=sha(phi), trace_sha=sha(TRACE[phi]), powers={})
        for power in range(7,11):
            h = 1<<power
            b = END//h+1
            L = A.jet(n,d,END+1,power)
            W = frob(ser[:b],power)
            m = mul(d[:b],iv[d[0]])
            v = frob(m[::-1],power)
            assert not red(mul(v,W),axis=0).any() and np.all(v[-1]==1)
            I = np.eye(35,dtype=Z)
            T = A.jet(I,d[:,:1],END+1,power)
            for j,(name,p,r,mu) in enumerate(masks):
                c = coeffs[j]
                phi = red(mul(c,n),axis=0)
                table = A.active(r,h).T
                z = A.linear(table,L)
                eq(red(mul(W,z),axis=0),phi)
                # k=b-1: the replacement y can be 0, or a retained input word.
                z0 = z ^ mul(v,z[-1])
                assert not z0[-1].any()
                eq(red(mul(W,z0),axis=0),phi)
                z1 = z0 ^ mul(v,n[b-1])
                eq(z1[-1],n[b-1])
                eq(red(mul(W,z1),axis=0),phi)
                # Independent column tests at one denominator per set and cut.
                y = A.linear(table,T)
                y ^= mul(v[:,:1],y[-1])
                eq(red(mul(W[:,:1],y),axis=0),c[:,0])
                stats = lift(W,c,n)
                stats.update(Z_sha=sha(z),replaced_sha=sha(z1),
                             lost_if_dropped=int((red(mul(W[:-1],z[:-1]),axis=0)!=phi).sum()))
                checks[name]['per_input'][label]['powers'][str(power)] = stats
        print('VERIFIED phases, projection and inverse',label,n.shape[1],flush=True)
    total = sum(v.shape[1] for v in selected.values())
    return dict(masks=checks, fields_per_shear=total*4*len(masks),
                all_n_columns=35*len(selected)*4*len(masks), failures=0, edge_lifts=lift_edges())


ARCHIVE = LAB.parent/'dqi_astra76_grandfusion_q889/RESULTS.json'

def qualification(profiles):
    src = read(ARCHIVE)
    ref = src['official']
    assert src['build']==76 and src['Q']==889 and src['status']=='PASS'
    assert not ref['phase_errors'] and not ref['value_errors']
    baseline = dict(build=76,Q=src['Q'],sha256=src['sha256'],mean_T=ref['mean_T'],
                    score_B=ref['mean_score']/1e9)
    old = sum(ref['stage_means'][s] for s in ('converter','chien','converter_return'))
    outside = ref['mean_T']-old
    ratio = baseline['score_B']/(baseline['Q']**2*baseline['mean_T'])
    def bill(q,t):
        return ratio*q*q*(outside+t)
    assert abs(bill(889,old)-baseline['score_B'])<1e-10
    costs = []
    terms = read(LAB/'source76/tower_terms.json')['terms']
    assert len(terms)==42
    for p in profiles:
        t = p['t']
        v = next(x for x in CHAIR['grouped']['weighted_ports'] if x['power']==t)
        words = max(p['ranks'])
        q = 13+12*(36+words)
        multiplies = p['ordered_product_floor']
        costs.append(dict(h=p['h'], word_floor=words, Q_floor_D_fixed=q,
            outside_only_score_floor_B=bill(q,0),
            separated_pass_floor_same_order_at_Q889=(words+36)//37,
            products=multiplies, same_tensor_both_directions_T=84*multiplies,
            supplied_high_T=v['gate_T'],
            block_if_same_tensor_and_supplied_high_T=84*multiplies+v['gate_T'],
            whole_if_same_tensor_and_supplied_high_floor_B=bill(q,84*multiplies+v['gate_T'])))
    return baseline,dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
        physical_candidate=False,official_run=False,upload=False,
        reference_block_T=old,reference_outside_T=outside,
        limits='Ordered affine field layers only, simultaneous live field words. '
               'Fixed D and 13 spectator bits. Same global #76 penalty and outside work. '
               '84 T assumes separately charged 42-term products and exact inverse replay. '
               'No such tariff asserted with HMR, different tensors, or fusion.',
        ordered=costs,
        open='The rank-one update requires the full C(d), a pivot, zero handling and return. '
             'No physical cost or HMR claim. Interleaved or high-degree maps and restricted-domain implementations remain open.')

def provenance():
    files = [HERE/'check.py',ARCHIVE,LAB/'source76/tower_terms.json',A.A32/'front.py',
             LAB/'free_width_arch_30/neon_bridge/check.py',LAB/'free_width_arch_29/max_frontier/check.py',
             PHASE/'max_cartier/check.py',PHASE/'max_cartier/REPORT.md']
    files += [PHASE/'chair'/(k+'35.py') for k in ('domain','open','frontier','series','middle')]
    files += [PHASE/'receipts'/(k+'.json') for k in CHAIR]
    return {f.relative_to(LAB.parent).as_posix():digest(f) for f in files}

def write(name,obj):
    data = json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    f = HERE/name
    f.write_text(data,encoding='utf-8',newline='\n')
    assert read(f)==json.loads(data)
    print('VERIFIED',name,digest(f),flush=True)

def main():
    masks = public()
    r,rd = masks[0][2],masks[2][2]
    assert r[-1] and rd[-1]
    profiles = [ordered(t,[r,rd]) for t in range(7,11)]
    bounds = [grade_bound(t,k) for t in range(7,11) for k in range(12-t)]
    ref,proj = qualification(profiles)
    hit = collision(r)
    fact = no_fibre(r)
    print('VERIFIED no 35-factor',fact['gcd_degrees'],flush=True)
    selected,counts = subset(masks)
    tests = verify(masks,selected)
    details = dict(track='max_shear',license='Apache-2.0',sources_sha256=provenance(),
        input='Original 70 columns of free_width_arch_06/tmp/tape.npy, mmap r. '
              'run_76_batch is called before reversing polynomial coefficients.',
        charts=counts, word_tests=tests, collision=hit, no_zero_chair=fact,
        split_mask=dict(roots=list(range(1,36)), quotient_sha=sha(np.pad(r[37:],(2,0))),
                        exact_zero_rows=64),
        monic_degree_bounds=bounds, ordered_cuts=profiles,
        masks_for_ordered_minors=['chair','split'], polynomial_obstruction=polynomial_obstruction(),
        scope='Monic section, all d and n, GF(4096)-linear n. '
              'Rank bounds on control functions modulo degree below t. '
              'The specific eight-way collision also holds on actual synthetic S1/S2 pairs.')
    result = dict(VERIFIED=details,PROJECTED=proj,CERTIFIED=ref)
    write('receipt.json',result)
    hand = dict(track='max_shear',build=False,net_saving=None,physical_candidate=False,
         receipt_sha256=digest(HERE/'receipt.json'), script_sha256=digest(HERE/'check.py'),
         VERIFIED=dict(weighted=counts['weighted']['counts'], historical=counts['historical']['counts'],
             directed=counts['directed']['counts'], fields_per_shear=tests['fields_per_shear'],
             all_n_columns=tests['all_n_columns'], degree7_rank_floor=1085,
             attained_if_injectivity_ignored=1085, ordered_h128=profiles[0]['ranks'],
             no_chair_degree35_factor=True, split_directed_zero=64,
             collision_size=hit['largest_collision'], collision_scale=hit['common_scale'],
             copied_4=hit['original_4'], local_repair_4=hit['local_repair_4']),
         PROJECTED=proj,
         takeaway='For nonzero C(d), at most three F-linear rank-one shears suffice if C and W are supplied. '
                  'A zero functional requires an extra bit across the fixed terminal for arbitrary n. '
                  'Avoiding the 1120-entry table algebraically does not price C. '
                  'A low-degree single pass is too wide, and fixed copied words fail even on synthetic original #76 pairs.')
    write('handoff.json',hand)

if __name__ == '__main__':
    main()

