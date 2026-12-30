# SPDX-License-Identifier: Apache-2.0
r"""Interleaved rectangular reads, fixed public DQI [4095,4025,71] only.
Run here with python -I -B ..\guard.py check.py under the specified CPU prefix.
Word-level falsifier, no emission. Source attribution in REPORT.md.
"""
from pathlib import Path
from collections import Counter
import math, json, hashlib, sys, os
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
CHAIR = HERE.parent / "chair"
sys.path.insert(0, str(CHAIR))
import open35 as op
from frontier35 import rank
from front import F, P, zeros, mul, sq, iv, prod, divide, sha, canon, eq, digest, read, old
assert Path.cwd() == HERE and sys.flags.isolated and sys.dont_write_bytecode
assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
assert digest(old(30) / "neon_bridge/check.py") == "1da17fea3f883c931b350dc7baa51e824d7962c390c0bcd677d5c1576d23f05d"
Z, red = np.uint16, np.bitwise_xor.reduce
Q, N, L = 4096, 35, 4027
STRIDES = (8, 16, 32, 64, 128)
US = P.build_76_tables()
XU = mul(np.arange(Q), np.asarray(US['U_eval']))
TR = np.array([P.gf_trace12(i) for i in range(Q)], np.uint8)
assert XU[1:].all() and TR.max() == 1
# Each sufficient interpolation determinant has total degree j in nonzero residues.
PIVOT_DEG = sum(range(1,34))
CHOICES = (Q-1)**34 * (Q-1-PIVOT_DEG)
ORDERS = [t for t in range(35,4096) if 4095%t == 0]

def bits(x):
    return int(x-1).bit_length()

def breadth(t):
    return (4095//t)*math.comb(t,35)*CHOICES

def ncols(h):
    return (L-1)//h+1

def gaps(w,b,t):
    # All zero coordinates inside each window intersected with [1,b).
    return sum(int(i%t > t-35) for i in range(w,b))

def grid(h,width):
    # Allow a shortened first/last interval and an arbitrary public grid offset.
    # H_0 may be handled separately. Every other index belongs to a window.
    b = ncols(h)
    layers = []
    for off in range(width):
        best = (0,)
        for s in range(1+off-width,b,width):
            a,c = max(1,s),min(b,s+width)
            if c<=a:continue
            for t in ORDERS:
                if t>=b+34:continue
                g = gaps(a,c,t)
                p = (bits(breadth(t))+12*g,t,a,c-1,g)
                best=max(best,p)
        layers.append(best)
    return dict(width=width,offsets=len(layers),min_Q=min(layers)[0],
                blocked_at_Q889=sum(v[0]>889 for v in layers),
                witness_by_offset=layers)



def group_proof(h, r):
    # Consecutive patches of the lower side can cross the edge of [14h,21h).
    # In that case pessimistically grant 12 fresh bits for EACH outside symbol.
    b = ncols(h)
    v = min(35,b)
    lo,top = 14*h,21*h
    entries = []
    for off in range(35):
        loc = max(((min(i+35,top)-max(i,lo),i)
                   for i in range(off,top,35)))
        overlap,j = loc
        outside = 35-overlap
        obs = max(0,21+outside)
        i = j+np.arange(35)[:,None]+h*np.arange(v)
        m = np.where(i<L,r[i%L],0).astype(Z)
        rm = rank(m)
        # 12*(35+v) independent bits on the unrestricted success set.
        # Fixed support leaves <= (obs+1) varying symbols in these observables.
        q_raw = max(0,12*(35+v-obs-1)) + bits(CHOICES)
        q_bilin = max(0,24*rm-12*(obs+1)) + bits(CHOICES)
        entries.append(dict(off=off,j=j,overlap=overlap,raw_Q=q_raw,
                            rank_F=rm,formal_compressed_Q=q_bilin))
    def lower(key):
        return min(row[key] for row in entries)
    if h<=64:
        assert lower("rank_F")==35 and lower("formal_compressed_Q")>889
    assert lower("raw_Q")>889
    return dict(h=h,lower_interval=[lo,top-1],upper_interval=[0,v-1],
                min_overlap=lower('overlap'),min_raw_Q=lower('raw_Q'),
                min_rank=lower('rank_F'),min_formal_compressed_Q=lower("formal_compressed_Q"),
                offsets=entries)

def rank2(words):
    """Affine rank over F2 via exact row reduction, 8 columns at a time."""
    # Group rows of 12-bit words into integers, subtract one fixed row.
    # Identity coefficient order within a word is irrelevant to rank.
    nrows,nwords = words.shape
    assert nwords%2==0 and words.dtype==np.uint16 and words.max()<4096
    x = words[:,::2].astype(np.uint32) | (words[:,1::2].astype(np.uint32)<<12)
    bb = np.ascontiguousarray(x,dtype='<u4').view(np.uint8).reshape(nrows,-1,4)
    packed = np.ascontiguousarray(bb[:,:,:3]).reshape(nrows,-1)
    nbits = 12*nwords
    assert packed.shape==(nrows,nbits//8)
    base = int.from_bytes(packed[0],'big')
    # Sorting by block pivot avoids reading high offsets in huge ints.
    buckets = [[] for _ in range(nbits//8)]
    def place(z):
        if z:buckets[(z.bit_length()-1)//8].append(z)
    for row in packed[1:]:
        place(base^int.from_bytes(row,'big'))
    del x,bb,packed
    result = 0
    for b in reversed(range(nbits//8)):
        p = b*8
        # The table is all linear combinations of independent pivot rows
        # chosen for this byte. Only use previously inserted pivots.
        table = {0:0}
        for z in buckets[b]:
            a = z>>p
            old = table.get(a)
            if old is not None:
                place(z^old)
            else:
                result += 1
                table.update({a^k:z^v for k,v in table.items()})
        buckets[b]=None
    return result

def low_step(x,d,w):
    # nd^(2w-1) = nd^(w-1) d^w. d is already Frobenius-twisted.
    y = zeros(70*w,x.shape[1])
    for u,a in enumerate(d):
        o = u*w
        y[o:o+len(x)] ^= mul(x,a)
    return y

# (first multiple, exclusive end multiple, pole count outside the erased term)
SLABS=((14,21,21),(9,13,26),(22,26,26))

def domains(h):
    for x,y,m in SLABS:
        extra=7 if m==21 else 3
        yield x*h-extra,y*h+extra,m,x*h,y*h

def rank_profile(rows):
    # This is an offline independence witness, not workspace for the device.
    # Include 7 or 3 neighboring low coefficients to allow straddling tiles.
    profiles={}
    for h in STRIDES:
        for i,k,m,a,c in domains(h):
            count=k-i+ncols(h)
            profiles[h,i]=dict(low=[i,k-1],high=[0,ncols(h)-1],symbols=count,bits=12*count,
                               rows=12*count+65)
    witnesses={key:zeros(r['rows'],r['symbols']+r['symbols']%2) for key,r in profiles.items()}
    last = max(x["rows"] for x in profiles.values())
    assert len(rows)>=last
    for j in range(0,last,256):
        y = rows[j:min(j+256,last)]
        d,n = y[:,:36].T[::-1],y[:,36:].T[::-1]
        reciprocal = divide(np.ones_like(d[:1]),d,504)
        a = n
        factor=d
        for w in (1,2,4,8,16,32,64):
            a = low_step(a,factor,w)
            factor=sq[factor]
            h = w*2
            if h<8:continue
            u=op.frob(reciprocal[:ncols(h)],h.bit_length()-1)
            for i,k,_,_,_ in domains(h):
                r=profiles[h,i]
                count=min(r['rows']-j,len(y))
                if count<=0:continue
                W = witnesses[h,i][j:j+count]
                W[:,:k-i]=a[i:k,:count].T
                W[:,k-i:r['symbols']]=u[:,:count].T
    del reciprocal, factor, a, u, W
    for key,r in profiles.items():
        w=witnesses.pop(key)
        r['word_sha256']=sha(w[:,:r["symbols"]])
        r['affine_binary_rank']=rank2(w)
        print('VERIFIED affine',key,r['affine_binary_rank'],r['bits'],flush=True)
        assert r['affine_binary_rank']==r['bits']
        del w
    return dict(source_sha256=sha(rows[:last]),sampling="weighted rows 0,9,18,...",
                joint_readouts={f"h{h}_from{i}":u for (h,i),u in profiles.items()})


def masks():
    coeff,raw,mu,weight=op.masks()
    p,r=op.opened(coeff)
    ref = read(HERE.parent/'receipts/opening.json')['VERIFIED']
    eq(weight,XU)
    assert sha(p)==ref['opening_sha'] and sha(r)==ref['effective_sha']
    tests=[(p,r,mu)]
    # Independently designed sparse boundary mask and a second random mask.
    rng=np.random.default_rng(76350771)
    u=zeros(L)
    u[[2,34,35,36,127,128,129,1791,1792,2687,2688,4025,4026]]=P.EXP[1:14]
    tests.append((zeros(70),u,mul(weight,op.eval_poly(u,np.arange(Q,dtype=Z)))))
    c=rng.integers(0,Q,4095,dtype=Z)
    a,v=op.opened(c)
    tests.append((a,v,mul(weight,op.eval_poly(c,np.arange(Q,dtype=Z)))))
    for p,r,mu in tests:
        assert len(r)==L and not r[:2].any()
        x=np.arange(Q,dtype=Z)
        eq(mul(x,op.eval_poly(p,x))^mul(weight,op.eval_poly(r,x)),mu)
    return tests



def rem2(a,k):
    lo = zeros(a.shape[1])
    hi = lo.copy()
    for c in a[::-1]:
        lo,hi = c^mul(k,hi),lo^hi
    return lo,hi

def reduce_pair(D,N):
    # Independent direct polynomial reduction in F[X], including terminal swap.
    assert len(D)==36 and len(N)==35
    d,n=D.copy(),N.copy()
    for j,node in enumerate(US['slot_node']):
        k=US['kap'][node]
        x,y=rem2(d,k)
        a,b=rem2(n,k)
        norm=sq[a]^mul(a,b)^mul(k,sq[b])
        assert norm.all()
        u=mul(mul(x,a^b)^mul(k,mul(y,b)),iv[norm])
        v=mul(mul(x,b)^mul(y,a),iv[norm])
        if j==0:first=np.vstack((u,v))
        w=d.copy()
        w[:-1]^=mul(u,n)
        w[1:]^=mul(v,n)
        z=zeros(len(w)-2,w.shape[1])
        for i in reversed(range(len(z))):
            z[i]=w[i+2]
            w[i+1]^=z[i]
            w[i]^=mul(k,z[i])
        assert not w[:2].any()
        d,n=n,z
    assert len(d)==3 and len(n)==2
    reg=n[0]!=0
    p0=mul(d[0],iv[n[0]])
    p1=mul(d[1]^mul(p0,n[1]),iv[n[0]])
    lam=np.where(reg,d[2]^mul(p1,n[1]),d[0])
    assert np.all(reg|(n[1]!=0)) and lam.all()
    return iv[lam],first,int((~reg).sum())

def synthetic(x,e):
    assert x.shape==e.shape and len(x)==35 and x.all() and e.all()
    assert np.diff(np.sort(x,axis=0),axis=0).all()
    S=P.moments_batch(x,e)
    reasons,D,N,p0,aux=P.run_76_batch(S.T.astype(np.int32))
    assert not any(reasons)
    assert not aux['tail_swaps'] and not aux['h_fl'] and not aux['C_fl']
    d,n=op.rational(x,mul(e,XU[x]))
    scale,first,swaps=reduce_pair(d,n)
    eq(first,p0)
    assert aux["s_fl"]==swaps
    eq(D,mul(d,scale))
    eq(N,mul(n,scale))
    return S,D.astype(Z),N.astype(Z),aux

def independent_determinants(x):
    # For each j, one residue pattern certifies that det_j is not identically zero.
    # Matrix entry for X^i * N/D is in the remainder ring modulo M_j.
    # Check all determinants in a single fixed nonzero 35-point support by
    # zeroing all but j residues, without passing these patterns to a circuit.
    x=x.reshape(35,1)
    d,_=op.rational(x,np.ones_like(x))
    M=[1]; checkpoints=[]
    for j,node in enumerate(US['slot_node'],1):
        M=P.poly_mul_scalar(M,[US['kap'][node],1,1])
        m=np.asarray(M,dtype=Z)[:,None]
        v=zeros(35,1);v[:j]=1
        _,n=op.rational(x,v)
        cols=[]
        for a in (d,n):
            for i in range(j):
                z=zeros(max(len(a)+i,2*j),1);z[i:i+len(a)]=a
                cols.append(op.rem(z,m)[0])
        mat=np.hstack(cols)
        assert mat.shape==(2*j,2*j) and rank(mat)==2*j
        checkpoints.append(sha(mat))
    return checkpoints

def fixed_fiber():
    rng=np.random.default_rng(76350890)
    periods=[]
    samples=32
    xs=[]
    for t in ORDERS:
        if t>=ncols(8)+34:continue
        stride=4095//t
        u=rng.integers(0,stride,size=samples)
        pos=np.stack([rng.choice(t,size=35,replace=False) for _ in range(samples)]).T
        x=P.EXP[u+stride*pos].astype(Z)
        assert np.all(P.EXP[(P.LOG[x]*t)%4095]==P.EXP[(u*t)%4095])
        periods.append(t);xs.append(x)
    xx=np.hstack(xs)
    ee=rng.integers(1,Q,size=xx.shape,dtype=Z)
    _,D,N,aux=synthetic(xx,ee)
    g=divide(np.ones_like(D[:1]),D[::-1],504)
    rows=[]
    for i,t in enumerate(periods):
        v=g[:,i*samples:(i+1)*samples]
        idx=np.flatnonzero(np.arange(504)%t > t-35)
        assert not v[idx].any()
        rows.append(dict(order=t,cosets=4095//t,subsets_per_coset=math.comb(t,35),
                         accepted_at_least=breadth(t),input_bits=bits(breadth(t)),
                         sweep_Q_34_zero_symbols=bits(breadth(t))+408,
                         witnesses=samples,zero_H_checks=samples*len(idx),zero_H_failures=0))
    sub=P.EXP[(4095//21)*np.arange(21)].astype(Z)
    # Outside the subgroup take a fixed 14 points, varied together with all weights.
    other=P.EXP[1:15].astype(Z)
    x=np.concatenate([other,sub])
    e=rng.integers(1,Q,(35,512),dtype=Z)
    e[14:,1::2]=e[14:,::2]
    assert np.any(e[:14,1::2]!=e[:14,::2],axis=0).all()
    xx=np.tile(x[:,None],(1,e.shape[1]))
    S,D,N,aux2=synthetic(xx,e)
    d=mul(D[::-1],iv[D[-1]])
    n=mul(N[::-1],iv[D[-1]])
    eq(d,np.tile(d[:,:1],(1,512)))
    A,na=op.rational(xx[:14],mul(e[:14],XU[xx[:14]]))
    B,nb=op.rational(xx[14:],mul(e[14:],XU[xx[14:]]))
    assert (B[0]==1).all() and (B[-1]==1).all() and not B[1:-1].any()
    eq(prod(A,B),d[::-1])
    eq(prod(A,nb)^prod(B,na),n[::-1])
    bands={}
    lo=n
    fac=d
    for w in (1,2,4,8,16,32,64):
        lo=low_step(lo,fac,w)
        fac=sq[fac]
        h=2*w
        if h<8:continue
        mid=lo[14*h:21*h]
        eq(mid[:,::2],mid[:,1::2])
        lost=np.any(lo[:14*h:2,::2]!=lo[:14*h:2,1::2],axis=0)
        assert lost.all()
        # Independent factorization of the entire normalized slab:
        # A^h B^(h-1) n_B, with B=1+z^21, B^(h-1)=sum z^(21*k).
        # Tiling n_B in periods of 21 gives its product with B^(h-1).
        direct=zeros(len(mid),len(e.T))
        t=op.frob(A[::-1],h.bit_length()-1)
        for k,row in enumerate(t):
            idx=np.arange((14-k)*h,(21-k)*h)%21
            direct ^= mul(nb[::-1][idx],row)
        eq(direct,mid)
        bands[h]=dict(rows=512,paired_independent_changes=int(lost.sum()),
                      entire_slab_words=int(mid.size),normalized_sha=sha(mid),
                      paired_failures=0,factorization_failures=0)
    return dict(high_fibers=rows,high_sha256=sha(g),high_bridge_stats=aux,
                low_support=x.tolist(),low_bridge_stats=aux2,low_fibers=bands,
                determinant_sha256=independent_determinants(x),
                reduction_slots=33,synthetic_admitted=len(g.T)+512,
                failed_direct_polynomial_reductions=0), (S,D,N,xx,e)



def recover(s):
    # Reference only, historical/directed data. Standard BM on 70 symbols,
    # followed by recovery of weights at all simple poles.
    c=zeros(71);c[0]=1
    old=c.copy()
    k,r,b=0,1,1
    for i in range(70):
        det=int(red(mul(c[:k+1],s[i-k:i+1][::-1])))
        if det:
            f=c.copy()
            c[r:] ^= mul(old[:-r],mul(det,iv[b]))
            if 2*k<=i:
                k,r,b,old=i+1-k,0,det,f
        r+=1
    assert k<=35 and c[k] and not c[k+1:].any()
    if not k:
        assert not s.any()
        return zeros(0),zeros(0)
    d=c[:k+1][::-1]
    x=np.flatnonzero(op.eval_poly(d,np.arange(Q,dtype=Z))==0).astype(Z)
    assert len(x)==k and x.all()
    num=np.array([red(mul(s[:k-i],d[i+1:])) for i in range(k)],dtype=Z)
    y=mul(x,op.eval_poly(d[1::2],sq[x]))
    assert y.all()
    e=mul(op.eval_poly(num,x),iv[y])
    assert e.all()
    return x,e

def targets(s,x,e,tests):
    return np.vstack([red(mul(mu[x],e),axis=0)^red(mul(p[:,None],s.T),axis=0)
                      for p,r,mu in tests])

def summarize(reasons,D,N):
    def degrees(z):
        return np.max(np.where(z!=0,np.arange(len(z))[:,None],-1),axis=0)
    a=np.array([not r for r in reasons])
    keep=np.flatnonzero(a)
    out=Counter(rows=len(reasons),admitted=len(keep),rejected=int((~a).sum()),
                zero_D0=int((D[0,keep]==0).sum()))
    assert np.all(D[-1,keep])
    for name,q in (("D",D),("N",N)):
        d=degrees(q)
        for t,ix in (("pass",a),("fail",~a)):
            nums,freq=np.unique(d[ix],return_counts=True)
            out.update({f"{t}_{name}_deg{int(i)}":int(v) for i,v in zip(nums,freq)})
    out.update(Counter(x for x in reasons if x))
    return out,keep

def replay(tests):
    group={}
    profile_rows=[]
    cases=[]
    seen=set()
    testp,testr,mu=tests[0]
    rvals=mul(XU,op.eval_poly(testr,np.arange(4096,dtype=Z)))
    dg=hashlib.sha256(); dgb=hashlib.sha256()
    g=Counter()
    for pos,k,x,e,S in op.arrays(False):
        err,D,N,_,_=P.run_76_batch(S.T.astype(np.int32))
        stats,ok=summarize(err,D,N)
        g.update(stats)
        assert not any(err)
        D,N=D.astype(Z),N.astype(Z)
        raw=red(mul(mu[x],e),axis=0)
        head=red(mul(testp[:,None],S.T),axis=0)
        eq(raw,head^red(mul(rvals[x],e),axis=0))
        dg.update(canon(raw));dgb.update(TR[raw].tobytes())
        # Verify the rational function (also for the rows with D(0)=0).
        f,v=op.rational(x,mul(e,XU[x]))
        eq(prod(D,v),prod(f,N))
        profile_rows.append(np.vstack((D,N)).T[(-pos)%9::9].copy())
        if k not in seen:
            seen.add(k)
            sl=slice(0,5)
            cases.append(("weighted",D[:,sl].copy(),N[:,sl].copy(),
                          targets(S[sl],x[:,sl],e[:,sl],tests)))
    assert g['rows']==g['admitted']==102400
    rc=read(HERE.parent/'receipts/domain.json')["VERIFIED"]
    assert dg.hexdigest()==rc['dot_sha'] and dgb.hexdigest()==rc['parity_sha']
    group["weighted"]=dict(g,field_sha=dg.hexdigest(),parity_sha=dgb.hexdigest(),
                           rational_errors=0,weights=sorted(seen))
    for label,i,s in op.chunks(False):
        if label=="weighted":continue
        assert i==0
        err,D,N,_,_=P.run_76_batch(s.T.astype(np.int32))
        stats,ok=summarize(err,D,N)
        x=zeros(35,len(s));e=zeros(35,len(s))
        for j,row in enumerate(s):
            xx,ee=recover(row)
            x[:len(xx),j]=xx;e[:len(ee),j]=ee
        eq(P.moments_batch(x,e),s)
        f,v=op.rational(x,mul(e,XU[x]))
        good=np.all(prod(D,v)==prod(f,N),axis=0)
        assert good[ok].all()
        group[label]=dict(stats,rational_errors=int((~good[ok]).sum()),
                          rejected_rational_mismatch=int((~good).sum()),
                          rejected_zero_input=int((~s.any(axis=1)&np.array([bool(z) for z in err])).sum()))
        cases.append((label,D[:,ok].astype(Z),N[:,ok].astype(Z),targets(s[ok],x[:,ok],e[:,ok],tests)))
    assert group["directed"]["rejected"]==74 and group["historical"]["admitted"]==14
    print("VERIFIED original chart",group,flush=True)
    return group,np.vstack(profile_rows),cases

def blocked_product(low,H,h):
    # Word oracle for the rectangular schedule. Both sets of operands are supplied
    # offline to check the identity, with NO claim to store them on the device.
    # Streaming 35x35 rectangles. Fuse the rows in a column via a common shift,
    # then compare all 4027 coefficients before applying the three public masks.
    y=zeros(L,H.shape[1])
    for a in range(0,len(low),35):
        for b in range(0,len(H),35):
            stop=min(35,len(H)-b,(L-1-a)//h+1-b)
            if stop<=0:break
            # Tile-local products, then XOR all diagonals i+h*j.
            mat=mul(low[a:a+35,None],H[None,b:b+stop])
            for j in range(stop):
                shift=a+h*(b+j)
                take=min(mat.shape[0],L-shift)
                y[shift:shift+take]^=mat[:take,j]
    return y

def triangular_count(h):
    rows,b=min(L,35*h),ncols(h)
    totals=Counter()
    for a in range(0,rows,35):
        for s in range(0,b,35):
            nr,nc=min(35,rows-a),min(35,b-s)
            ind=a+np.arange(nr)[:,None]+h*(s+np.arange(nc))
            valid=(ind>=2)&(ind<L)
            if not valid.any():continue
            totals["tiles"]+=1
            totals["products_including_repeated_mask_indices"]+=int(valid.sum())
            totals["full_35_square"]+=int(nr==nc==35 and valid.all())
            totals["band_products"]+=int((valid & ((a+np.arange(nr)[:,None]>=14*h)&
                                                    (a+np.arange(nr)[:,None]<21*h))).sum())
    return dict(totals)

def phase_replay(cases,tests):
    d=np.hstack([c[1] for c in cases])[::-1]
    n=np.hstack([c[2] for c in cases])[::-1]
    want=np.hstack([c[3] for c in cases])
    counts=Counter()
    for name,D,N,y in cases:counts[name]+=D.shape[1]
    assert sha(want[0,:counts["weighted"]])==read(HERE.parent/'receipts/opening.json')['VERIFIED']['target_sha']
    sample=d.shape[1]
    out={}
    wrong=Counter()
    dg=hashlib.sha256()
    for start in range(0,sample,128):
        b=slice(start,min(sample,start+128))
        denom,numer=d[:,b],n[:,b]
        exact=divide(numer,denom,L)
        dg.update(canon(exact.T))
        H=divide(np.ones_like(numer[:1]),denom,ncols(8))
        low=numer
        factor=denom
        for w in (1,2,4,8,16,32,64):
            low=low_step(low,factor,w)
            factor=sq[factor]
            h=w*2
            if h<8:continue
            u=op.frob(H[:ncols(h)],h.bit_length()-1)
            y=blocked_product(low[:L],u,h)
            eq(y,exact)
            dots=np.vstack([red(mul(r[:,None],y),axis=0) for p,r,mu in tests])
            eq(dots,want[:,b])
            eq(TR[dots],TR[want[:,b]])
            # Falsify skipping the very band used for the width proof.
            t=blocked_product(low[14*h:21*h],u,h)
            val=red(mul(t[:L-14*h],tests[0][1][14*h:,None]),axis=0)
            wrong[f'h{h}_changed_field']+=int((val!=0).sum())
            wrong[f'h{h}_changed_phase']+=int(TR[val].sum())
    for h in STRIDES:
        assert wrong[f'h{h}_changed_phase']>0
        out[h]=dict(triangular_count(h),field_words_checked=sample*L,
                    mask_field_checks=len(tests)*sample,phase_checks=len(tests)*sample,
                    failed_words=0,failed_field_masks=0,failed_phase=0)
    return dict(samples=dict(counts),rows=sample,per_stride=out,negative=dict(wrong),
                series_sha=dg.hexdigest(),mask_dots_sha=sha(want),mask_bits_sha=sha(TR[want]),
                weighted_target_sha=sha(want[0,:counts['weighted']]))




def second_fiber():
    # 26 fixed points on two distinct cosets of the multiplicative subgroup of size 13.
    # B=1+b z^13+c z^26. B^h times the degree-(9h-1) term has two holes.
    rng=np.random.default_rng(76350891)
    roots=P.EXP[(4095//13)*np.arange(13)]
    x=np.concatenate([P.EXP[2:11],roots,mul(roots,2)]).astype(Z)
    e=rng.integers(1,Q,(35,512),dtype=Z)
    e[9:,1::2]=e[9:,::2]
    xx=np.tile(x[:,None],(1,e.shape[1]))
    S,D,N,aux=synthetic(xx,e)
    d=mul(D[::-1],iv[D[-1]])
    n=mul(N[::-1],iv[D[-1]])
    eq(d,np.tile(d[:,:1],(1,512)))
    A,na=op.rational(xx[:9],mul(e[:9],XU[xx[:9]]))
    B,nb=op.rational(xx[9:],mul(e[9:],XU[xx[9:]]))
    assert np.array_equal(np.flatnonzero(B[:,0]),[0,13,26])
    eq(prod(A,B),d[::-1])
    eq(prod(A,nb)^prod(B,na),n[::-1])
    bands={}
    lo,fac=n,d
    a,aa=na[::-1],A[::-1]
    b,bb=nb[::-1],B[::-1]
    for w in (1,2,4,8,16,32,64):
        lo=low_step(lo,fac,w)
        fac=sq[fac]
        # Independent factorization of both pieces, including all non-slab words.
        a=multiply_lift(a,aa,w)
        b=multiply_lift(b,bb,w)
        aa,bb=sq[aa],sq[bb]
        h=2*w
        if h<8:continue
        output=zeros(35*h,e.shape[1]);omitted=output.copy()
        for i,v in enumerate(aa):
            output[i*h:i*h+len(b)]^=mul(b,v)
        for i in [0,13,26]:
            omitted[i*h:i*h+len(a)]^=mul(a,bb[i])
        eq(output^omitted,lo)
        whole=np.vstack((lo[9*h:13*h],lo[22*h:26*h]))
        assert not omitted[9*h:13*h].any() and not omitted[22*h:26*h].any()
        eq(whole[:,::2],whole[:,1::2])
        lost=np.any(lo[:9*h,::2]!=lo[:9*h,1::2],axis=0)
        assert lost.all()
        bands[h]=dict(rows=512,paired_independent_changes=int(lost.sum()),
                      entire_slab_words=int(whole.size),normalized_sha=sha(whole),
                      paired_failures=0,factorization_failures=0)
    return dict(support=x.tolist(),bridge_stats=aux,paired=bands,
                synthetic_admitted=512,failed_direct_polynomial_reductions=0), (S,D,N,xx,e)

def multiply_lift(a,b,w):
    out=zeros(len(a)+w*(len(b)-1),a.shape[1])
    for j,c in enumerate(b):
        out[w*j:w*j+len(a)]^=mul(a,c)
    return out

def tile_costs(h,r):
    # Evaluate each natural grid tile. Arbitrary angular polarization is allowed:
    # independent-side bilinear phase of field rank k has F2 polar rank 24*k.
    rows,b=min(L,35*h),ncols(h)
    totals=Counter(compressed_blocked_pairs=0,compressed_blocked_tiles=0,compressed_blocked_nonzero_pairs=0)
    blocked=[]
    for a in range(0,rows,35):
        for s in range(0,b,35):
            nr,nc=min(35,rows-a),min(35,b-s)
            ind=a+np.arange(nr)[:,None]+h*(s+np.arange(nc))
            valid=(ind>=2)&(ind<L)
            if not valid.any():continue
            cnt=int(valid.sum())
            totals["all_pairs"]+=cnt
            totals["all_tiles"]+=1
            totals["nonzero_R_pairs"]+=int((valid&(r[ind%L]!=0)).sum())
            in_any=np.zeros((nr,1),dtype=bool)
            for i,k,m,l,z in domains(h):
                inside=(a+np.arange(nr)[:,None]>=l)&(a+np.arange(nr)[:,None]<z)
                in_any|=inside
                if a<i or a+nr>k:continue
                outside=nr-int(inside.sum())
                rm=rank(np.where(valid,r[ind%L],0).astype(Z))
                q0=bits(CHOICES)+12*(nr+nc-m-1-outside)
                q1=bits(CHOICES)+24*rm-12*(m+1+outside)
                if q0<=889:continue
                assert q0>=q1
                totals['raw_blocked_tiles']+=1
                totals['raw_blocked_pairs']+=cnt
                wgt=int((valid&(r[ind%L]!=0)).sum())
                totals['raw_blocked_nonzero_pairs']+=wgt
                if q1>889:
                    totals['compressed_blocked_tiles']+=1
                    totals['compressed_blocked_pairs']+=cnt
                    totals['compressed_blocked_nonzero_pairs']+=wgt
                # Width lower bounds apply to this exposure, not for the circuit.
                blocked.append([a,s,nr,nc,m,outside,rm,q0,max(bits(CHOICES),q1)])
            totals['inside_slab_pairs']+=int((in_any&valid).sum())
    assert totals["all_pairs"]==triangular_count(h)["products_including_repeated_mask_indices"]
    assert totals['raw_blocked_pairs']*4>totals['all_pairs']
    return dict(counts=dict(totals),blocked_tiles=blocked)



def stream_sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def high_state_h128(rows,mask):
    # State immediately before contract() in the local grouped high transform.
    # These are values, not another gate simulation of the chair's circuit.
    head=rows[np.linspace(0,len(rows)-1,1792,dtype=np.int32)]
    xs=[]
    his=[]
    for j in range(0,len(head),128):
        p=head[j:j+128]
        d,n=p[:,:36].T[::-1],p[:,36:].T[::-1]
        reciprocal=divide(np.ones_like(d[:1]),d,32)
        scale=iv[d[:1]]
        norm=mul(reciprocal[1:],d[0])
        f=np.vstack((d[:1],norm,d[32:],scale))
        assert len(f)==37
        his.append(f.T)
        xs.append(op.jet(n,d,L,7).T)
    X,Y=np.vstack(xs),np.vstack(his)
    del xs,his
    l,u=14*128,21*128
    recs=[]
    for first in range(((l+34)//35)*35,u-34,35):
        A=np.column_stack((X[:1024,first:first+35],Y[:1024]))
        r=rank2(A)
        assert r==72*12
        h=first+np.arange(35)[:,None]+128*np.arange(32)
        m=np.where(h<L,mask[h%L],0).astype(Z)
        recs.append([first,r,rank(m)])
    assert len(recs)==24 and sum(x[2] for x in recs)==350
    # In this support class the high state, no matter how encoded, depends
    # only on d_0. The whole lower slab has 21 varying symbols in addition.
    floors={w:bits(CHOICES)+12*(37+w-22) for w in [24,25,29,30,32,35]}
    assert floors[24]<=889<floors[25]
    print('VERIFIED normalized panel',len(recs),floors,flush=True)
    # Cover all contiguous subintervals of size <=35. Prove the rank modulo
    # the full 37-word normalized high interface AND the 35 unmodified N words.
    # A 70-word interval starting at the previous multiple of 35 always suffices.
    chunks=[]
    print("VERIFIED baseline rank",rank2(np.column_stack((head[:,36:],Y))),flush=True)
    for a in range(0,L,35):
        stop=min(a+70,L)
        A=np.column_stack((head[:,36:],Y,X[:,a:stop]))
        p=A.shape[1]
        if p%2:A=np.column_stack((A,zeros(len(head),1)))
        ra=rank2(A)
        assert ra<=12*p
        chunks.append([a,stop-1,ra,12*p-ra])
        if a%700==0:print("VERIFIED conditional rank",a,ra,12*p,flush=True)
        if a+35>=L:break
    print("VERIFIED independence modulo normalized high and N",len(chunks),flush=True)
    return dict(rows=1024,source_sha=sha(head[:1024]),high_state_sha=sha(Y[:1024]),
                high="d0, d0*H[1:32], d[32:36], 1/d0",
                low="nd^127, consecutive 35 within [1792,2688), grid from zero",
                symbols_high=37,columns=["first_low","affine_rank_bits","field_rank_mask"],
                windows=recs,bounds_Q_for_independent_low_word_counts=floors,
                maximum_low_whole_words_at_889=24,
                all_intervals=dict(rows=len(head),source_sha=sha(head),full_low_sha=sha(X),
                    high_state_sha=sha(Y),columns=["first_low","last_low","affine_rank_including_high_and_N","deficit_bits"],
                    coverage=chunks))

def checkpoint(mask,baseline,real):
    # This separate case keeps the high state once. Each panel supplies
    # Z_s(I) in place, invokes the chair's dense contract() on the active
    # prefix, then returns to the same (normalized high,N) before proceeding.
    # Even extra wires, all spectator bits and arbitrary HMR are granted.
    qfloor=889
    fee=read(HERE.parent/'receipts/grouped.json')["VERIFIED"]["projected_input_gate"]
    fixed=fee['gate_T']-fee['stages_T']['phase']
    assert fixed==17558 and fee['stages_T']['phase']==42*31
    # At start i: mask rows m[j], columns 0..b-1. Independent first b rows
    # imply rank min(width,b) for every prefix. Compute exceptions directly.
    ranks=np.zeros((L,35),np.int16)
    terminal=np.zeros(L,np.int32)
    short=[]
    for a in range(L):
        b=(L-1-a)//128+1
        w=min(35,L-a)
        ids=a+np.arange(w)[:,None]+128*np.arange(b)
        mat=np.where(ids<L,mask[ids%L],0).astype(Z)
        # Exact stipulated dense read: one multiplication for each s>0.
        terminal[a]=42*(b-1)
        if rank(mat[:min(b,w)])==min(b,w):
            ranks[a,:w]=np.minimum(b,np.arange(1,w+1))
        else:
            ranks[a,:w]=[rank(mat[:k]) for k in range(1,w+1)]
            short.append([a,ranks[a,:w].tolist()])
    qend=math.ceil(math.sqrt(310e9/(baseline["score_factor"]*baseline["rest_T"])))
    q=np.arange(qfloor,qend+1,dtype=np.int32)
    # DP[a,Q] = minimum prescribed phase plus mandatory changes of span
    # over all consecutive partitions, cells of length 1..35, any order.
    dp=np.zeros((L+1,len(q)),np.int32)
    policy=np.zeros((L,len(q)),np.uint8)
    deficits=[s[3] for s in real["all_intervals"]["coverage"]]
    assert len(deficits)==(L+34)//35
    penalties={e:2*np.maximum(0,12*np.arange(36)[:,None]-(q[None,:]-864)-e) for e in set(deficits)}
    for a in reversed(range(L)):
        w=min(35,L-a)
        v=dp[a+1:a+1+w]+penalties[deficits[a//35]][ranks[a,:w]]
        z=np.argmin(v,axis=0)
        policy[a]=z+1
        dp[a]=terminal[a]+v[z,np.arange(len(q))]
    bounds=dp[0]+fixed
    scores=baseline["score_factor"]*(baseline["rest_T"]+bounds)*q.astype(float)**2/1e9
    best=int(np.argmin(scores))
    def trace(i,w=None):
        a=0
        total_t=changes=terminal_only=0
        intervals=[]
        while a<L:
            k=min(w,L-a) if w else int(policy[a,i])
            r=int(ranks[a,k-1])
            terminal_only+=int(terminal[a])
            changes+=int(penalties[deficits[a//35]][r,i])
            intervals.append(k)
            a+=k
        total_t=terminal_only+changes+fixed
        assert w or total_t==bounds[i]
        return dict(Q=int(q[i]),widths=intervals,phase_without_inputs_T=fixed+terminal_only,
                    independent_span_floor_T=changes,total_floor_T=total_t,
                    whole_score_floor_B=round(float(baseline["score_factor"]*(baseline["rest_T"]+total_t)*int(q[i])**2/1e9),9))
    cases={w:trace(0,w) for w in [24,32,35]}
    assert cases[24]['phase_without_inputs_T']==125624 and cases[35]['phase_without_inputs_T']==91772
    # Compare fixed and unconstrained panel widths.
    print("PROJECTED checkpoint",trace(0)["total_floor_T"],int(q[best]),float(scores[best]),flush=True)
    verified=dict(persistent_bits=864,fixed_high_excluding_contract_T=fixed,template_product_T=42,
         masks_rank_sha=sha(ranks),prefix_exceptions=short,
         rank_deficit_bits_by_block=deficits,widths_checked=[qfloor,qend],first_width_where_other_stages_exceed_310B=qend,
         fixed_partitions=cases,optimized_at_Q889=trace(0),best_lower_bound_over_Q=trace(best),
         dp_total_T_floor_by_Q=list(map(int,bounds)))
    return dict(scope="Conditional exact dense contract per contiguous panel of 1..35 with unchanged normalized 37-word high state. N restored between panels. Bounds for the specified public mask, not a physical implementation.",**verified)


def benchmark():
    archive=LAB.parent/'dqi_astra76_grandfusion_q889/RESULTS.json'
    stage=LAB/'s3_chien_s2_council_01/RESULTS.json'
    a=read(archive);r=read(stage)
    assert a['Q']==889 and a['build']==76 and a['status']=='PASS'
    baseline=dict(name="#76",Q=a['Q'],charged_T=a['official_mean_T'],
                  B=a['official_mean_score']/1e9,sha256=a['sha256'])
    m=r['VERIFIED']['reconstructed_means']
    s=m['converter']+m['converter_return']+m['chien']
    ratio=r['PROJECTED']['R0']
    rest=baseline['charged_T']-s
    assert abs(ratio*889**2*baseline['charged_T']/1e9-baseline['B'])<1e-8
    return baseline,dict(score_factor=ratio,rest_T=rest,S3_scan_S3_return_T=s)

def write(name,value):
    raw=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)
    (HERE/name).write_text(raw+"\n",encoding="utf-8")
    print("VERIFIED",name,digest(HERE/name),flush=True)

def main():
    tests=masks()
    mask=tests[0][1]
    ref,budget=benchmark()
    chart,rows,cases=replay(tests)
    fiber,t1=fixed_fiber()
    fiber2,t2=second_fiber()
    for tag,(S,D,N,x,e) in (("coset21",t1),("coset13x2",t2)):
        cases.append((tag,D[:,:32],N[:,:32],targets(S[:32],x[:,:32],e[:,:32],tests)))
    phase=phase_replay(cases,tests)
    print("VERIFIED blocked contractions",phase['samples'],phase['negative'],flush=True)
    del S,D,N,x,e,t1,t2,cases
    real=high_state_h128(rows,mask)
    payments=checkpoint(mask,budget,real)
    prof=rank_profile(rows)
    intervals={h:group_proof(h,mask) for h in STRIDES}
    natural={h:tile_costs(h,mask) for h in STRIDES}
    cuts={h:[grid(h,w) for w in (35,34,32,31,30)] for h in STRIDES[:-1]}
    qs=sorted(set([889,900,912,924,926,936,960,996,1006,984,1020]+
                 [r['min_Q'] for rs in cuts.values() for r in rs if r['min_Q']>889]))
    budget['strict_upper_limit_on_whole_replacement_T']={
        q:{str(b): round(b*1e9/(q*q*budget['score_factor'])-budget['rest_T'],6)
           for b in (290,300)} for q in qs}
    print('PROJECTED thresholds',budget,flush=True)
    auth=HERE.parent/'receipts'
    provenance={f'chair/{p}.py':digest(CHAIR/(p+'.py'))
                for p in ('domain35','open35','frontier35','series35','middle35')}
    provenance.update({f'receipts/{p}.json':digest(auth/(p+'.json'))
                       for p in ('domain','opening','frontier','series','grouped')})
    for p in (old(30)/"neon_bridge/check.py",old(6)/"tmp/tape.npy",
              LAB/"s3_scalar_01/chair/front.py",LAB/"s3_chien_s2_council_01/RESULTS.json",
              LAB.parent/"dqi_astra76_grandfusion_q889/RESULTS.json"):
        provenance[str(p.relative_to(LAB.parent)).replace('\\','/')]=stream_sha(p)
    assert stream_sha(old(6)/"tmp/tape.npy")=="70082bc1642a7616e25172628a15b395afe34f3e8c20c435c3ced7b657352799"
    assert prof["joint_readouts"]["h128_from1785"]["bits"]==11304
    verified=dict(scope="Exact width falsifiers for affine simultaneous window reads and formal bilinear tile compression. Arithmetic checks only. No physical candidate.",
        sources_sha256=provenance,original_s1_s2=chart,
        tested_masks=[dict(opening_sha=sha(p),effective_sha=sha(r),mu_sha=sha(mu),
                           nonzero_after_opening=int(np.count_nonzero(r))) for p,r,mu in tests],
        blocked_phase=phase,independence=prof,normalized_high_interface=real,
        allowed_weight35_per_support=dict(nonzero_amplitude_tuples=(Q-1)**35,
            sufficient_max_degree_sum=PIVOT_DEG,success_at_least=CHOICES,ceil_log2=bits(CHOICES)),
        special_supports=[fiber,fiber2],
        raw_or_formal_mixed_tiles_by_low_offset=intervals,
        natural_grid=natural,
        natural_grid_columns=["first_low","first_high","row_count","column_count",
                              "remaining_poles","rows_outside_slab","field_mask_rank",
                              "lower_bound_Q_raw","lower_bound_Q_formal_compressed"],
        moving_high_grid=cuts,
        high_grid_witness_columns=["lower_bound_Q","order","first_high","last_high","zero_count"],
        minimum_upper_view_drop_h128_35_low_whole_words=6,
        simultaneous_max_bits_inside_primary_slab_and_H_Q889=889-bits(CHOICES)+12*22)
    projected=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
        official_run=False,upload=False,gate_candidate=False,HMR_checked=None,
        assumptions="Only conditional budgets reuse all other stages and the #76 zero-error factor. No new circuit estimate.",
        budgets=budget,checkpoint=payments)
    hand=dict(lane="max_fold",build=False,net_saving=None,new_score=None,
        VERIFIED=dict(minimum_Q_raw_grid={h:v['min_raw_Q'] for h,v in intervals.items()},
              minimum_Q_formal_grid={h:v['min_formal_compressed_Q'] for h,v in intervals.items()},
              counts={h:v['counts'] for h,v in natural.items()},
              high35_grid_min_Q={h:v[0]["min_Q"] for h,v in cuts.items()},
              exact_domain_rows=chart["weighted"]["admitted"]+chart["directed"]["admitted"]+chart["historical"]["admitted"],
              normalized_high_interface=real,split_rows_per_cut=phase['rows'],tested_masks=len(tests),
              main_limit="At h=128 do not keep all 32 high and any 30 independent low words from the central slab. 35+32 costs at least 960 Q. With all 37 normalized chair words, keep at most 24 independent low words there. Tile-local compression is not excluded.",
              open="Narrow/staggered or nonlinear views, mixed identities exploiting shared d and nonuniform tiles."),
        PROJECTED=projected)
    write("receipt.json",dict(VERIFIED=verified,PROJECTED=projected,CERTIFIED=ref))
    write("handoff.json",hand)

if __name__=="__main__":
    main()






