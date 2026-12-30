# SPDX-License-Identifier: Apache-2.0
r"""VQCC DQI. Moving product residual. Word arithmetic, no circuit generation.
Reproduce from max_gauge with the prescribed prefix and python -I -B ..\guard.py check.py.
"""
from pathlib import Path
import sys
import hashlib
import json
from collections import Counter
from functools import lru_cache

here = Path(__file__).resolve().parent
lab = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(lab/'free_width_arch_08'/'chair'))
import jump2 as j

np, ag, mul, sq, I = j.np, j.ag, j.mul, j.sq, j.I
blank, eq, prod, cut = j.blank, j.eq, j.prod, j.cut
sites = tuple(range(9,35,2))
ROOT = np.empty(4096, np.int32)
xs = np.arange(4096, dtype=np.int32)
ROOT[sq(xs)] = xs
eq(sq(ROOT), xs)


def series(a, b, n):
    if not n or not len(a) or not len(b):
        return blank(n, a.shape[1])
    if len(a) > len(b):
        a,b = b,a
    return j.series(a[:n], b[:n], n)


def times_sq(p, x, n):
    """p(z) x(z)^2 mod z^n. No odd positions of x^2 are allocated."""
    y = blank(n, p.shape[1])
    for i,xi in enumerate(sq(x[:(n+1)//2])):
        k = min(n-2*i, len(p))
        if k:
            y[2*i:2*i+k] ^= mul(p[:k],xi)
    return y


def E_low(a,b,y,n):
    # E=A Y + z^2 B E^2. The nonlinear feedback is strictly triangular.
    assert n <= len(y)
    e = series(a,y,n)
    for i in range((n-1)//2 if len(b) else 0):
        k = min(len(b),n-2-2*i)
        e[2+2*i:2+2*i+k] ^= mul(b[:k],sq(e[i]))
    return e


def C_low(a,b,y,n):
    # C=A C^2 + z^2 B Y. C0 is the NONZERO root. A shorter y is allowed
    # only if its implicit continuation cannot affect the requested output.
    c = blank(n,a.shape[1])
    if not n:
        return c
    assert a[0].all()
    if len(b) and n > 2:
        assert not b[:max(0,n-2-len(y))].any()
        c[2:] = series(b,y,n-2)
    c[0] = I[a[0]]
    k = min(len(a),n)
    c[1:k] ^= mul(a[1:k],sq(c[0]))
    for i in range(1,(n+1)//2):
        k = min(len(a),n-2*i)
        c[2*i:2*i+k] ^= mul(a[:k],sq(c[i]))
    return c


def gamma4(a,y):
    # Gamma = (A^2 + z^4 B^2 Gamma^2) Y. Here g=Y[:2].
    t = mul(y[:4],sq(a[0]))
    if len(a)>1:
        t[2:] ^= mul(y[:2],sq(a[1]))
    return t


def det(t):
    return sq(t[1]) ^ mul(t[0],t[2])


def packet(a,y):
    r,s,t,u = gamma4(a,y)
    delta = sq(s)^mul(r,t)
    assert delta.all()
    h = mul(np.stack((delta,mul(s,t)^mul(r,u),sq(t)^mul(s,u))),
            sq(mul(a[0],I[delta])))
    g = y[:2]
    # alpha=a^2 H g. L is exactly its first two entries.
    alpha = mul(prod(h,g),sq(a[0]))
    return h,g,alpha,sq(mul(a[0],y[0]))


def advance_pair(a,b,y):
    """Two grades on Delta != 0, including y0=0. Only half the series enters."""
    n = len(y)
    assert n>=4 and n%2==0
    h,g,alpha,e2 = packet(a,y)
    d,q = prod(h,a),prod(g,a)
    if len(b):
        d[2:] ^= prod(alpha[:2],b)
        q[2:] ^= mul(b,e2)
    if n==4:
        return d,q,y[:0]
    r = n//2
    # The last tap of A and B cancels in U_r+p V_r, so discard both.
    aa,bb = a[:r],b[:r-2]
    e = E_low(aa,bb,y,r+1)
    c = C_low(aa,bb,y,r+1)
    # a^2 P = alpha. Equivalently the two operands are U=E/a, R=U+p a C.
    # Combine the scalar factors with the four taps, never rescale the tail.
    coef = mul(ROOT[alpha],I[a[0]])
    v = e[3:r+1] ^ mul(c[3:r+1],mul(sq(a[0]),y[0]))
    out = y[4:].copy()
    for parity in range(2):
        out[parity::2] ^= sq(mul(coef[parity],v)^mul(coef[parity+2],e[2:r]))
    return d,q,out


def undo_rows(d,q):
    # Determinant inverse as in jump2.inverse. No E, old pivot or old scale.
    prod4 = series(d,q,4)
    l = prod4[:2]
    e2 = sq(q[0])
    top = mul(d,e2)^prod(l,q)
    assert not top[:2].any()
    a = top[2:]
    assert a[0].all()
    inv = sq(I[a[0]])
    g = mul(series(a,q,2),inv)
    num = sq(mul(q[0],d[2])^mul(d[0],q[2]))^mul(l[1],prod4[3])
    h = mul(np.vstack((series(a,d,2),num)),inv)
    low = prod(g,d)^prod(h,q)
    assert not low[:4].any()
    return a,low[4:],h,g,l,e2


def undo_pair(d,q,w):
    # Independent inverse. z^4 Y' is XORed with H L C'^2 and z^4 g e^2 E'^2.
    a,b,h,g,l,e2 = undo_rows(d,q)
    r = 2+len(w)//2
    c = C_low(d,q,w,r)
    e = E_low(d,q,w,r-2)
    y = times_sq(prod(h,l),c,2*r)
    y[4:] ^= w ^ times_sq(mul(g,e2),e,len(w))
    eq(y[:2],g)
    return a,b,y


def single(a,b,y,h):
    """Ordinary or gap h, prefix and fallback only. F uses a nonzero pivot."""
    n = len(y)
    assert 2*h<=n and not y[:h-1].any() and y[h-1].all()
    v = times_sq(y[h-1:2*h],a,h+1)
    one = blank(h+1,a.shape[1])
    one[0] = 1
    f = ag.solve(one,v,h+1)
    d = prod(f,a)
    d[h+1:] ^= b
    q = j.sh(a,h-1)
    if n==2*h:
        return d,q,y[:0]
    e = E_low(a,b,y,(n+h)//2)
    # E has valuation h-1. Avoid downshifting a product with negative powers.
    t = times_sq(f,e[h-1:],n-h+1)
    return d,q,y[2*h:]^t[h+1:]


def unsingle(d,q,w,h):
    assert not q[:h-1].any() and q[h-1].all()
    a = q[h-1:]
    f = ag.solve(d,a,h+1)
    v = d^prod(f,a)
    assert not v[:h+1].any()
    n = len(w)+2*h
    c = C_low(d,q,w,(n-h)//2+1)
    y = j.sh(times_sq(f,c,n-h+1),h-1)
    y[2*h:] ^= w
    return a,v[h+1:],y


def align(z,level,k):
    # The sole transported state is a 71-word permutation. At a cut the
    # leading k-m zeros of Y physically precede A, whose leading word is live.
    u = z.copy()
    for m,ix in j.groups(level):
        h = k-m
        assert h>=0
        if not h:
            continue
        a,b,y = ag.decode(z[:,ix],m)
        assert not y[:h].any()
        # A padded row starts with zero. ag.encode requires an attained row.
        u[0,ix] = y[0]
        u[1:2*k+1:2,ix] = np.vstack((y[1:h],a))
        u[2:2*k+1:2,ix] = np.vstack((y[h:2*h],b))
    return u


def unalign(z,k):
    level = k-j.first(np.vstack((z[:1],z[1:2*k+1:2])))
    assert (level>=0).all()
    u = z.copy()
    for m,ix in j.groups(level):
        h = k-m
        if h:
            d,q,y = ag.decode(z[:,ix],k)
            u[:,ix] = ag.encode(d[h:],q[h:],np.vstack((d[:h],q[:h],y)))
    return u,level


def gaps(z,level,lo,hi,back,stats):
    for m in (range(hi,lo,-1) if back else range(hi)):
        ids = np.flatnonzero(level==m)
        if not len(ids):
            continue
        a,b,y = ag.decode(z[:,ids],m)
        first = j.first(b if back else y[:hi-m])
        for pos,ix in j.groups(first):
            h = pos+1
            if not back and m+h>hi:
                continue
            assert h<=m if back else m+h>lo
            at = ids[ix]
            step = unsingle if back else single
            z[:,at] = ag.encode(*step(a[:,ix],b[:,ix],y[:,ix],h))
            level[at] = m-h if back else m+h
            if not back:
                stats['jump_'+str(h)] += len(at)


def traverse(frame,lo,hi,back,stats):
    z,level = unalign(frame,hi if back else lo)
    taken = np.zeros(len(level),bool)
    if lo:
        ids = np.flatnonzero(level==(hi if back else lo))
        if not back:
            stats['incomplete'] += len(level)-len(ids)
        if len(ids):
            a,b,y = ag.decode(z[:,ids],hi if back else lo)
            valid = (j.A0(a,b) if back else det(gamma4(a,y)))!=0
            if not back:
                stats['singular'] += j.pop(~valid)
                stats['singular_nonzero'] += j.pop((y[0]!=0)&~valid)
            if valid.any():
                at = ids[valid]
                taken[at] = True
                a,b,y = a[:,valid],b[:,valid],y[:,valid]
                if not back:
                    jumps = j.pop(y[0]==0)
                    stats['pair_gap2'] += jumps
                    stats['pair_regular'] += len(at)-jumps
                    stats['jump_1'] += 2*(len(at)-jumps)
                    stats['jump_2'] += jumps
                z[:,at] = ag.encode(*(undo_pair if back else advance_pair)(a,b,y))
                level[at] = lo if back else hi
    if not taken.all():
        gap,deg = z[:,~taken],level[~taken]
        gaps(gap,deg,lo,hi,back,stats)
        z[:,~taken],level[~taken] = gap,deg
    return align(z,level,lo if back else hi),taken


# In-place word schedule for the tail alone. The normalization is on row taps,
# never a multiplication by a reciprocal on each coefficient of the tail.
def bands(n):
    hi = n//2-1
    while hi>=2:
        lo = (hi+1)//2+1
        assert hi+1 < 2*lo <= 2*hi
        yield lo,hi
        hi = lo-1


def tri(x,taps,inverse):
    # Unit lower triangular multiply in descending order, solve in ascending.
    for i in (range(len(x)-1) if inverse else range(len(x)-2,-1,-1)):
        k = min(len(x)-i-1,len(taps)-1)
        if k:
            x[i+1:i+1+k] ^= mul(taps[1:k+1],x[i])


def feedback(x,f,inverse):
    for i in (range((len(x)-1)//2-1,-1,-1) if inverse else range((len(x)-1)//2)):
        k = min(len(f),len(x)-2*i-2)
        if k:
            x[2+2*i:2+2*i+k] ^= mul(f[:k],sq(x[i]))


def band_tail(a,b,y,alpha,back):
    # Inputs include original y[:4]. Rest of y is the old or the new tail.
    order = list(bands(len(y)))
    if back:
        order.reverse()
    coeff = ROOT[alpha]
    for lo,hi in order:
        # D0=1 and at most hi more row taps. K,F are shorthand for external
        # coefficient requests, not claims about concurrent scratch registers.
        x = y[:hi+2]
        d = mul(a[:hi+1],I[a[0]])
        f = mul(b[:hi-1],a[0])
        k = cut(d,max(len(d),len(f)+2)).copy()
        k[2:2+len(f)] ^= mul(f,x[0])
        tri(x,d,False)
        feedback(x,f,False)
        # Now x=U, with the cancelled top taps omitted.
        for r in range(2):
            y[2*lo+r:2*hi+2:2] ^= sq(mul(coeff[r+2],x[lo:hi+1]))
        tri(x,k,False)
        tri(x[1:],d,True)
        # K U+p = D R, with R0=0. Keep p in x[0] throughout.
        for r in range(2):
            y[2*lo+r:2*hi+2:2] ^= sq(mul(coeff[r],x[lo+1:hi+2]))
        tri(x[1:],d,False)
        tri(x,k,True)
        feedback(x,f,True)
        tri(x,d,True)


def band_check(a,b,y,d,q,w):
    # The forward pass only gets A,B,Y. The reverse gets D,Q,Y_new.
    alpha = packet(a,y)[2]
    work = y.copy()
    band_tail(a,b,work,alpha,False)
    eq(work[:4],y[:4])
    eq(work[4:],w)
    aa,bb,h,g,l,e2 = undo_rows(d,q)
    c = np.stack((I[d[0]],mul(d[1],sq(I[d[0]]))))
    head = times_sq(prod(h,l),c,4)
    back = np.vstack((head,w))
    band_tail(aa,bb,back,mul(prod(h,g),sq(aa[0])),True)
    eq(back,y)
    eq(a,aa)
    eq(b,bb)


def triangular_price(n,t):
    return sum(n-i for i in range(1,min(n,t)))


def prices():
    rows = []
    for m in sites:
        n = 70-2*m
        cuts = []
        cost = 0
        for lo,hi in bands(n):
            t = hi+2
            d,f = min(m+1,hi+1),min(m,hi-1)
            k = max(d,f+2)
            feedback_M = sum(min(f,t-2*i-2) for i in range((t-1)//2))
            one = triangular_price(t,d)+feedback_M+triangular_price(t,k)+triangular_price(t-1,d)
            cost += 2*one+4*(hi-lo+1)
            cuts.append([lo,hi])
        assert sum(b-a+1 for a,b in cuts)==n//2-2
        rows.append(dict(m=m,n=n,bands=cuts,in_place_M_each_way=cost,
                         final_four_products_M_each_way=4*(n//2-2)))
    total = sum(v['in_place_M_each_way'] for v in rows)
    last = sum(v['final_four_products_M_each_way'] for v in rows)
    return dict(sites=rows,both_directions_M=2*total,both_directions_at_42T_per_M=84*total,
                output_terms_both_M=2*last,output_terms_both_at_42T_per_M=84*last)


# The following code is a validation harness. No reference frame or tape column
# is passed to the production direction of a step.
def y_from_e(a,b,e):
    rhs = e.copy()
    if len(b) and len(e)>2:
        rhs[2:] ^= times_sq(b,e,len(e)-2)
    return ag.solve(rhs,a,len(e))


def check_vs_j(a,b,y):
    # Independent reference exposes e only in the harness.
    e = E_low(a,b,y,len(y))
    eq(y_from_e(a,b,e),y)
    d,q,w = advance_pair(a,b,y)
    dd,qq,ee = j.forward(a,b,e)
    eq(d,dd)
    eq(q,qq)
    eq(w,y_from_e(dd,qq,ee))
    for old,back in zip((a,b,y),undo_pair(d,q,w)):
        eq(old,back)
    band_check(a,b,y,d,q,w)
    return d,q,w


def stress():
    # Test every nonzero reciprocal scale, separately on both valid arms.
    rng = np.random.default_rng(907714)
    scale = np.arange(1,4096,dtype=np.int32)
    a = rng.integers(0,4096,(10,len(scale)),dtype=np.int32)
    b = rng.integers(0,4096,(9,len(scale)),dtype=np.int32)
    a[0] = scale
    y = rng.integers(0,4096,(52,len(scale)),dtype=np.int32)
    formal = {}
    for gap in (False,True):
        y[0] = 0 if gap else scale
        y[1] = scale[::-1]
        singular = det(gamma4(a,y))==0
        if gap:
            assert not singular.any()
        y[2,singular] ^= 1
        d,q,w = check_vs_j(a,b,y)
        sc = np.roll(scale,99)
        dd,qq,ww = check_vs_j(mul(a,sc),mul(b,I[sc]),y)
        eq(mul(dd,sc),d)
        eq(qq,mul(q,sc))
        eq(ww,w)
        formal['gap2' if gap else 'regular'] = len(sc)
    y[0] = scale
    t = gamma4(a,y)
    y[2] ^= mul(det(t),I[mul(t[0],sq(a[0]))])
    assert not det(gamma4(a,y)).any()
    d,q,w = single(a,b,y,1)
    assert not w[0].any()
    for before,after in zip((a,b,y),unsingle(d,q,w,1)):
        eq(before,after)
    formal['delta0_nonzero_e_fallback'] = len(scale)
    # A decision at the last tap needs y[r] even after identity transport.
    # This is a local algebraic input, not a claim about a sampled RS word.
    a,b = blank(10,2),blank(9,2)
    a[0]=a[9]=b[0]=1
    witness = {}
    for name,pref in [('regular',[1,0,1,0]),('gap2',[0,1,1,0])]:
        y = blank(52,2)
        y[:4] = np.asarray(pref,dtype=np.int32)[:,None]
        y[26,1] = 1
        d,q,w = check_vs_j(a,b,y)
        eq(d[:,:1],d[:,1:])
        eq(q[:,:1],q[:,1:])
        diff = (w^y[4:])[:,0]^(w^y[4:])[:,1]
        assert diff[-2:].any()
        witness[name] = dict(head=pref,delta_correction_last_two=diff[-2:].tolist())
    return dict(scales=formal,sharp_prefix=dict(m=9,A_nonzero_ones=[0,9],B_nonzero_ones=[0],
                   flip_Y_index=26,others_zero=True,examples=witness))


def affine_rank(frame):
    # Rank of the binary columns as Boolean functions, modulo constants.
    basis = {}
    for word in frame:
        u = word^word[0]
        for i in range(12):
            x = int.from_bytes(np.packbits((u>>i)&1).tobytes(),'little')
            while x:
                k = x.bit_length()
                if k not in basis:
                    basis[k] = x
                    break
                x ^= basis[k]
    return len(basis)


def obstruction(z):
    # First 2048 weighted full and nonsingular inputs at the degree-9 cut.
    a,b,y = ag.decode(z,9)
    u = mul(E_low(a,b,y,27),I[a[0]])
    v = mul(C_low(a,b,y,27),a[0])
    r = u ^ mul(v,y[0])
    raw = affine_rank(z)
    joint = affine_rank(np.vstack((z,u[2:26],r[3:27])))
    assert raw==852 and joint==raw+48*12
    return dict(rows=z.shape[1],cut_sha256=j.sha(z),rank_input=raw,rank_joint=joint,
                operands='U[2:26], R[3:27]',extra_words=48,extra_rank_bits=joint-raw,
                at_889_max_complete_extra_operands=(889-raw)//12,deficit_bits=joint-889)


def compare_reference(z,k,ref,m):
    got,deg = unalign(z,k)
    eq(m,deg)
    for i,ix in j.groups(deg):
        a,b,e = ag.decode(ref[:,ix],i)
        x,q,y = ag.decode(got[:,ix],i)
        eq(x,a)
        eq(q,b)
        eq(y,y_from_e(a,b,e))


def terminal(z):
    raw,deg = unalign(z,35)
    eq(deg,j.degree_code(raw[1:]))
    dk = j.emit(raw)
    # The verifier here compares a representative only. No competition verifier.
    norm = mul(dk[:36],I[dk[35]])
    pk = j.stress.divide(prod(j.end.P2,dk[36:]),norm)[1]
    incoming = j.recover(dk)
    out = align(incoming,j.degree_code(incoming[1:]),35)
    eq(out,z)
    return out,dk,pk,norm


def run():
    trials = stress()
    print('VERIFIED reciprocal scales and both tail orders',trials,flush=True)
    tape = j.data6()
    ref7 = j.rec7('chain')['VERIFIED']['cohorts']
    total = Counter()
    cohorts = {}
    witness = None
    samples = {k:[] for k in sites}
    sample_counts = {k:Counter() for k in sites}
    for name in ('historical','directed','weighted'):
        source = tape[j.COHORTS[name]]
        stats = Counter()
        hashes = j.Hs('D_K','normalized_D','pk','recovered_S','cut9','cut35')
        refn = 0
        for pos,batch in j.pieces(source,4096):
            s = batch[:70]
            init = np.vstack((j.homogeneous(s.shape[1]),s))
            z,_ = traverse(init,0,9,False,stats)
            hashes['cut9'].update(j.canonical_bytes(z))
            # The previous full-residual algorithm is an external comparator,
            # run on all historical/directed data and 128 weighted trajectories.
            nref = min(len(s[0]),max(0,128-pos)) if name=='weighted' else len(s[0])
            if nref:
                ref = init[:,:nref].copy()
                level = np.zeros(nref,np.int32)
                j.move(ref,level,0,9,False,Counter())
                compare_reference(z[:,:nref],9,ref,level)
                refn += nref
            checks = {}
            for k in sites:
                oldhash = j.sha(z)
                nxt,take = traverse(z,k,k+2,False,stats)
                checks[k] = (oldhash,j.sha(take))
                if nref:
                    expected = j.two(ref,level,k,False,Counter())
                    eq(take[:nref],expected)
                    compare_reference(nxt[:,:nref],k+2,ref,level)
                if name=='weighted' and witness is None:
                    assert k==9 and j.pop(take)>=2048
                    witness = obstruction(z[:,np.flatnonzero(take)[:2048]])
                # Save only small isolated word fixtures. They do not enter
                # any subsequent step, dispatch, terminal or return.
                gap = take & (z[2*k+1]==0)
                hit = np.flatnonzero(gap)
                ordinary = np.flatnonzero(take & ~gap)[:max(0,96-sample_counts[k][name])]
                if len(hit)+len(ordinary):
                    samples[k].append(z[:,np.concatenate((hit,ordinary))])
                    sample_counts[k][name] += len(ordinary)
                    sample_counts[k]['gap2'] += len(hit)
                z = nxt
            hashes['cut35'].update(j.canonical_bytes(z))
            z,dk,pk,norm = terminal(z)
            for key,arr in (('D_K',dk),('pk',pk),('normalized_D',norm)):
                hashes[key].update(j.canonical_bytes(arr))
            # Neither a degree register nor the forward decisions are inputs.
            for k in reversed(sites):
                z,chosen = traverse(z,k,k+2,True,stats)
                assert (j.sha(z),j.sha(chosen))==checks[k]
            z,_ = traverse(z,0,9,True,stats)
            eq(z,init)
            hashes['recovered_S'].update(j.canonical_bytes(z[1:]))
        hashed = j.hexes(hashes)
        assert hashed['pk']==ref7[name]['hashes']['pk']
        actual = {k:v for k,v in stats.items() if k.startswith('jump_') and v}
        expected = {k:v for k,v in ref7[name]['statistics'].items() if k.startswith('jump_') and v}
        assert actual==expected,(actual,expected)
        assert sum(stats[k] for k in ('incomplete','singular','pair_gap2','pair_regular'))==13*len(source)
        cohorts[name] = dict(rows=len(source),reference_trajectories=refn,stats=dict(stats),
                             hashes=hashed,failed=0)
        total.update(stats)
        print('VERIFIED',name,len(source),dict(stats),flush=True)
    tested = 0
    for k in sites:
        data = np.hstack(samples[k])
        a,b,y = ag.decode(data,k)
        check_vs_j(a,b,y)
        tested += data.shape[1]
    assert sum(c['gap2'] for c in sample_counts.values())==total['pair_gap2']
    summary = dict(rows=len(tape),weighted=102400,historical=14,directed=664,
                   windows=13*len(tape),valid_regular=total['pair_regular'],
                   valid_gap2=total['pair_gap2'],delta_zero=total['singular'],
                   delta_zero_nonzero_e=total['singular_nonzero'],incomplete=total['incomplete'],
                   isolated_band_pairs=tested,
                   exact_reference_trajectories=sum(x['reference_trajectories'] for x in cohorts.values()),
                   forward_B_R_conversions=0,inverse_B_R_conversions=0,boundary_GF4096_words=71,
                   selector_mismatches=0,frame_mismatches=0,terminal_mismatches=0,raw_mismatches=0)
    scope = ('Cuvinte GF(4096) de la (1,S) la (D,K) și retur. Coordonata Y=EC, '
             'salturi și grad codificat. Programul pe benzi este testat separat.')
    measurements = prices()
    verify = dict(scope=scope,summary=summary,cohorts=cohorts,
                  band_samples=sample_counts,formal=trials,simultaneous_read_witness=witness,
                  tape_sha256=j.sha(tape),check_sha256=j.digest(here/'check.py'),
                  jump2_sha256=j.digest(Path(j.__file__)))
    missing = ['Program de porți pentru rânduri, coeficienți, control și selecția gradului',
               'Costul prefixului, al excepțiilor și al ieșirii D,K',
               'Curățarea și lățimea globală, faza, HMR și Chien']
    projected = dict(build=False,net_saving=None,full_T=None,full_Q=None,new_score=None,
        band_model=measurements,
        limits='Numai cele 13 cozi pe traseul cu Delta nenul. Produse directe la 42 T/M. '
               'Coeficienții normalizați sunt furnizați. Prețul nu este o limită generală.',
        missing=missing)
    handoff = dict(track='max_gauge',source_call=r'python -I -B ..\guard.py check.py',scope=scope,
        verified=dict(**summary,rank_input=witness['rank_input'],rank_joint=witness['rank_joint']),
        projected=dict(band_M_both=measurements['both_directions_M'],
                       band_T_both_at_42T_per_M=measurements['both_directions_at_42T_per_M'],
                       full_T=None,full_Q=None),missing=missing,build=False,net_saving=None)
    assert j.psutil.Process().memory_info().peak_wset<400_000_000
    for file,body in [('receipt.json',dict(VERIFIED=verify,PROJECTED=projected)),('handoff.json',handoff)]:
        (here/file).write_text(json.dumps(body,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')
    print('VERIFIED',summary,witness,flush=True)
    print('PROJECTED',handoff['projected'],flush=True)


if __name__=='__main__':
    run()

