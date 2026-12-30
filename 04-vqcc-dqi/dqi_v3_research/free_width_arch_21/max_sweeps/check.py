# SPDX-License-Identifier: Apache-2.0
"""Isolated binary pencils at the last S3 writes of the fixed public #76 decoder.
Original clean-room derivations. No circuit is generated. A scan port is an input.
"""
from pathlib import Path
from functools import reduce
from itertools import product
from collections import Counter
import json, hashlib, operator
import numpy as np
here=Path(__file__).resolve().parent
lab=here.parents[1]
src=lab/'source76'
sc=lab/'s3_chien_s2_council_01'
ref9=lab/'free_width_arch_09'
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def xor(x):return reduce(operator.xor,x,0)
def equal(x,y):assert np.array_equal(x,y),(np.shape(x),np.shape(y))
def gm(a,b):
    v=0
    while b:
        if b&1:v^=a
        a=(a<<1)^(0x1053 if a>=2048 else 0)
        b>>=1
    return v
def gp(a,n):
    t=1
    while n:
        if n&1:t=gm(t,a)
        n>>=1;a=gm(a,a)
    return t
def total(seq):return reduce(gm,seq,1)
e=[1]
for i in range(4094):e.append(gm(e[-1],2))
assert len(set(e))==4095 and gm(2,e[-1])==1
E=np.asarray(e+e+[0]*8194,np.int32)
L=np.full(4096,8191,np.int32);L[e]=np.arange(4095)
I=np.array([gp(i,4094) for i in range(4096)],np.int32)
def mul(a,b):return E[L[a]+L[b]]
sq=mul(np.arange(4096),np.arange(4096))
root=sq.copy();root[sq]=np.arange(4096)
def wt(a):return sum(gm(a,1<<i).bit_count() for i in range(12))
def places():
    # chart63.places: original characteristic-two arithmetic, no source imports.
    costs=[]
    for j in range(34,4096,2):
        d=j^gm(j,j)^2048
        costs.append((2*wt(j)+wt(d)+wt(int(I[d])),d))
    v=[d for _,d in sorted(costs)[:8]][::-1]
    return v[1:]+v[:1]
ds=places()
g=next(k for k in range(2,4096) if gp(k,4)^k==1)
pts=[xor(gp(g,i) for i in range(4) if j>>i&1) for j in list(range(1,16))+[0]]
full=[0]
for k in (1,70,396,1068,1315,1615,2,4,8,16,32,2048):
    full.extend([a^k for a in full])
assert len(set(full))==4096
scan=full[70:]
x0=next(x for x in full[257:] if x not in pts)
def ge(a,x):
    r=0
    for v in reversed(a):r=gm(r,x)^v
    return r
def pm(a,b):
    c=[0]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        for j,y in enumerate(b):c[i+j]^=gm(x,y)
    return c
def scale(a,t):return [gm(x,t) for x in a]
def rem2(a,d):
    a=list(a)
    for i in range(len(a)-1,1,-1):
        a[i-1]^=a[i];a[i-2]^=gm(a[i],d)
    return a[:2]
def inv2(u,d):
    a,b=u
    r=int(I[gm(a,a^b)^gm(gm(b,b),d)])
    assert r
    return [gm(a^b,r),gm(b,r)]
def modpoly(seq):return reduce(pm,([d,1,1] for d in seq),[1])
P=modpoly(ds)
assert P[-2:]==[0,1] and all(ge(P,x) for x in range(4096))
def ev(a,x):
    v=a[-1]
    for f in a[-2::-1]:v=mul(v,x)^f
    return v
def prod(a,b):
    out=np.zeros((len(a)+len(b)-1,len(a[0])),np.int32)
    for i,t in enumerate(b):out[i:i+len(a)]^=mul(a,t)
    return out
def mulM(a,d):
    b=np.zeros((len(a)+2,*a.shape[1:]),np.int32)
    b[:-2]=mul(a,d);b[1:-1]^=a;b[2:]^=a
    return b
def mulL(a,r):
    b=np.zeros((len(a)+1,*np.broadcast_shapes(a.shape[1:],np.shape(r[0]))),np.int32)
    b[:-1]=mul(a,r[0]);b[1:]^=mul(a,r[1])
    return b
def qr(a,d):
    z=a.copy()
    for i in range(len(a)-1,1,-1):
        z[i-1]^=z[i];z[i-2]^=mul(z[i],d)
    return z[:2],z[2:]
def res(a,d):return qr(a,d)[0]
def ring(a,b,d):
    t=mul(a[1],b[1]);s=mul(a[0],b[0])
    return np.array([s^mul(d,t),mul(a[0]^a[1],b[0]^b[1])^s])
def div(a,b,d):
    ni=I[mul(b[0],b[0]^b[1])^mul(d,sq[b[1]])]
    return mul(ring(a,[b[0]^b[1],b[1]],d),ni),ni!=0
def step(a,b,d):
    h,ok=div(res(a,d),res(b,d),d)
    z=a.copy();z[:len(b)]^=mul(h[0],b);z[1:1+len(b)]^=mul(h[1],b)
    rest,low=qr(z,d)
    assert not np.any(rest) if ok.all() else not np.any(rest[:,ok])
    return h,low,ok
def valid(a,b,gamma,start,kind):
    # All ancestors have r=0, q=1. The source rows and the jet tests are
    # F-affine in z, checked at 0 and 1. Divisors below the varying head
    # depend only on (v,z), not on the low bit u. Divide just these slices.
    at=[0,1,4096,4097,8192,8193,12288,12289]
    A,B=a[:,at],b[:,at]
    def lines(w):
        p=w[::2,None];q=w[1::2,None]^p
        return (p^mul(q,line)).ravel()
    for j in reversed(range(start)):
        v=mulM(B,ds[j]);v[:len(A)]^=A
        A,B=mulM(A,ds[j]),v
    V=mul(A,gamma[at] if kind=='G' else 0);V[:-1]^=B
    z=lines(ev(V,x0)^mul(root[x0],ev(A,x0)))
    good=lines(A[-1])!=0
    for d in ds:
        ss=res(V,d)^ring(res(A,d),[root[d],1],d)
        good&=(lines(ss[0])|lines(ss[1]))!=0
    if kind=='E':
        # B at the chosen quadratic must be a unit, on all four lines.
        rb=res(b[:,at],ds[start]);full=(lines(rb[0])|lines(rb[1]))!=0
        if not full.all():return np.zeros_like(good),z
    ix=np.r_[0:4096,8192:12288]
    a,b=a[:,ix],b[:,ix]
    bottom=np.ones(8192,dtype=bool)
    for d in ds[start:]:
        _,c,k=step(a,b,d);_,e,l=step(b,c,d)
        bottom&=k&l
        a,b=c,e
    bottom&=b[0]!=0
    good&=np.repeat(bottom.reshape(2,-1),2,axis=0).ravel()
    return good,z
line=np.arange(4096,dtype=np.int32)
def rankbinary(rows):
    piv={}
    for v in rows:
        v=int(v)
        while v:
            k=v.bit_length()
            if k not in piv:piv[k]=v;break
            v^=piv[k]
    return len(piv)
def isolate(kind,i,j,diff):
    # t*g is zero in every physical chart coordinate except the indicated one.
    n=17-2*i
    m=n-(1 if kind=='C' else 2)
    d=ds[i];xs=pts[:m]
    if j<0: # one coordinate of the restored extension residue
        w=reduce(pm,([p,1] for p in xs),[1])
        rr=[diff,0] if j==-2 else [0,diff]
        t=rem2(pm(rr,inv2(rem2(w,d),d)),d)
    else:
        p=next(x for x in xs if x!=xs[j]);t=[p,1]
        w=reduce(pm,([x,1] for x in xs if x!=p and x!=xs[j]),[d,1,1])
        w=scale(w,gm(diff,int(I[ge(pm(t,w),xs[j])])))
    tw=pm(t,w)
    assert len(tw)==m+2
    assert rem2(tw,d)+[ge(tw,x) for x in xs]==[diff if k==j+2 else 0 for k in range(m+2)]
    return t,w
def cut_sites():
    # C and E words (n=3 has E(1) carried), then the two coordinates of each head.
    for i in range(8):
        for kind,b in [('C',1),('E',2)]:
            for j in range(-2,17-2*i-b if (i,kind)!=(7,'E') else 0):
                yield kind,i,j
    for j in range(18):yield 'G',0,j
def witness(site,diff,salt=0):
    # This is a 14-dimensional affine pencil in what remains after deletion.
    # Treat singular values as unconstrained. Do not prescribe a fictitious Z on them.
    kind,i,j=site
    seed=0x760000000000+((ord(kind)*256+i*32+j+2)<<24)+(diff<<8)+salt
    rng=np.random.default_rng(seed)
    u=np.repeat(np.arange(4,dtype=np.int32),4096)
    b0=u&1;b1=u>>1;z=np.arange(len(u),dtype=np.int32)&4095
    def rand(k):return rng.integers(0,4096,(k,1),dtype=np.int32)
    if kind!='G':
        t,w=isolate(kind,i,j,diff)
        t=np.array(t,np.int32)[:,None];w=np.array(w,np.int32)[:,None]
    for attempt in range(32):
        if kind=='G':
            a=rand(18)^np.zeros_like(z)
            a[j]^=diff*b1
            b=rand(17)^np.zeros_like(z);b[0]^=z
            gamma=rand(1)[0]^b0
        else:
            den=rand(len(w))^w*b1;ratio=rand(2)^t*b0
            low=rand(len(w)-1)^np.zeros_like(z);low[0]^=z
            row=mulM(low,ds[i])^mulL(den,ratio)
            if kind=='C':a,b=row,den
            else:a,b=mulM(den,ds[i]),row
            gamma=0
        ok,y=valid(a,b,gamma,i,kind)
        if not (np.sum((y==0).reshape(4,-1),axis=1)==1).all():continue
        fails=np.flatnonzero(~ok).tolist();hit=np.flatnonzero(y==0).tolist()
        if not ok[hit].all():continue
        # The xor of every affine function times a degree <=12 polynomial vanishes.
        cols=[k|16384 for k in fails];r=rankbinary(cols)
        marks=[k for k in hit if rankbinary(cols+[h|16384 for h in hit if h!=k])<rankbinary(cols+[h|16384 for h in hit])]
        if marks:
            return dict(site=list(site),diff=diff,attempt=attempt,holes=fails,hits=hit,
                        hole_rank=r,independent_root=marks[0])
    raise AssertionError((site,diff))
def pencils():
    sites=list(cut_sites())
    assert len(sites)==72+63+32+18
    receipts=[]
    for ix,k in enumerate(sites):
        rec=witness(k,1<<(ix%12));receipts.append(rec)
        if ix%32==0:print('PENCILS',ix,k,flush=True)
    return dict(words=len(sites),rational_C=72,rational_E=63,extension_halves=32,border=18,
            scan_x=x0,hole_totals=sum(len(t['holes']) for t in receipts),
            regular_inputs=len(receipts)*16384-sum(len(t['holes']) for t in receipts),
            trials=sum(t['attempt']+1 for t in receipts),certificates=receipts)

# #76 compact_finish.packed and fwalk_unified word contracts, derived anew.
# All arrays use *ascending* powers. Never read a payload oracle in forward().
poly=np.asarray(P,dtype=np.int32)[:,None]
squared_P=np.zeros((33,1),np.int32);squared_P[::2]=sq[poly]
def trimprod(a,d):
    t=a.copy()
    for i in range(len(t)-1,34,-1):
        t[i-35:i+1]^=mul(d,mul(t[i],I[d[-1]]))
    assert not t[35:].any()
    return t[:35]
def deriv(d):
    t=np.zeros_like(d[:-1]);t[::2]=d[1::2]
    return t
def port(D):
    A=root[D[1::2]];V=root[D[::2]];s=A[17]
    assert s.all()
    gamma=mul(V[17],I[s])
    B=V[:-1]^mul(A[:-1],gamma)
    return A,V,s,gamma,B
def walk(D,N=None):
    a,V,s,gamma,b=port(D)
    good=np.ones(len(s),bool)
    frames=[]
    if N is not None:
        H=mul(root[N[-1]],I[s])
        Y=np.stack((root[N[:34:2]]^mul(a[:17],H),root[N[1::2]]),axis=1)
    for i,d in enumerate(ds):
        jet=res(V,d)^ring(res(root[D[1::2]],d),[root[d],1],d)
        good&=(jet[0]|jet[1])!=0
        r,c,ok=step(a,b,d);good&=ok
        q,e,ok=step(b,c,d);good&=ok
        if N is not None:
            h,Y,ok=step(Y,c[:,None,:],d);assert ok.all()
        else:h=None
        frames.append((r,q,c,h))
        a,b=c,e
    good&=b[0]!=0
    if N is None:return frames,a,b,good
    assert good.all()
    return frames,a,b,H,Y[0]
def expand(r,q,c,e,d):
    b=mulM(e,d)^mulL(c,q)
    a=mulM(c,d)^mulL(b,r)
    return a,b
def unwind(frames,a,b):
    for i in reversed(range(8)):
        r,q,c,_=frames[i];equal(a,c)
        a,b=expand(r,q,a,b,ds[i])
    return a,b
# CRT factors are constants in each other quadratic algebra.
def cofactor(i,k=0):return total(ds[j]^ds[i] for j in range(k,8) if i!=j)
weights=[int(I[cofactor(i)]) for i in range(8)]
crt=[np.array(scale(modpoly(ds[:i]+ds[i+1:]),weights[i]),np.int32)[:,None,None] for i in range(8)]
def interpolate(a):
    out=np.zeros((16,*a[0][0].shape),np.int32)
    for i,h in enumerate(a):
        out[:-1]^=mul(crt[i],h[0]);out[1:]^=mul(crt[i],h[1])
    return out
def cross(i,q,c,slots):
    t=np.zeros_like(slots[-1])
    for j in range(i+1,8):
        f=ring(res(c,ds[j])[:,None,:],slots[j],ds[j])
        lam=gm(cofactor(i,i+1),int(I[gm(ds[i]^ds[j],cofactor(j,i+1))]))
        t^=mul(lam,f)
    return ring(q[:,None,:],t,ds[i])
def forward(D,N):
    A,V,s,gamma,B=port(D)
    frames,a,b,H,tau=walk(D,N)
    ra,rb=unwind(frames,a,b);equal(ra,A);equal(rb,B)
    tau=mul(tau,I[b[0]])
    sig=np.zeros_like(tau);slots=[None]*8
    for i in reversed(range(8)):
        r,q,c,h=frames[i]
        t=h^mul(q[:,None,:],tau)
        sig^=t[1];tau^=mul(r[1],sig)
        u=mul(cofactor(i,i+1),t)
        if i<7:u^=cross(i,q,c,slots)
        den=ring(q,res(c,ds[i]),ds[i])
        slots[i],ok=div(u,den[:,None,:],ds[i]);assert ok.all()
    jets=[]
    high=H^mul(gamma,tau[0])
    for i,d in enumerate(ds):
        a=res(A,d);v=res(V,d);u,w=slots[i][:,0],slots[i][:,1]
        z=ring(a,w,d)
        high^=mul(weights[i],z[1])
        jets.append(np.stack((ring(v,u,d)^ring(z,[0,1],d),ring(a,u,d)^ring(v,w,d)),axis=1))
    J=interpolate(jets)
    even=np.zeros((18,len(s)),np.int32);odd=even[:17].copy()
    even[:16]=J[:,0];odd[:16]=J[:,1]
    even[:17]^=mul(poly,high);even[1:]^=mul(poly,tau[1])
    odd^=mul(poly,tau[0]^mul(gamma,tau[1]))
    K=np.zeros_like(N);K[::2]=sq[even];K[1::2]=sq[odd]
    residue=prod(deriv(D),K)
    residue[:67]^=prod(N,squared_P)
    assert not trimprod(residue,D).any()
    return K
def backward(D,K):
    A,V,s,gamma,B=port(D)
    ep,op=root[K[::2]],root[K[1::2]]
    tau=np.stack((op[-1]^mul(gamma,ep[-1]),ep[-1]))
    H=ep[-2]^mul(gamma,tau[0])
    slots=[]
    for i,d in enumerate(ds):
        a=res(A,d);t=[root[d],1];v=res(V,d)^ring(t,a,d)
        y=res(op,d);x=res(ep,d)^ring(y,t,d)
        U,ok=div(x,v,d);assert ok.all()
        w,ok=div(y^ring(a,U,d),v,d);assert ok.all()
        H^=mul(weights[i],ring(a,w,d)[1])
        slots.append(np.stack((U^ring(t,w,d),w),axis=1))
    frames,a,b,ok=walk(D);assert ok.all()
    tops=[]
    for i,(r,q,c,_) in enumerate(frames):
        v=ring(q,res(c,ds[i]),ds[i])
        y=ring(v[:,None,:],slots[i],ds[i])
        if i<7:y^=cross(i,q,c,slots)
        tops.append(mul(I[cofactor(i,i+1)],y))
    sig=np.bitwise_xor.reduce([t[1] for t in tops])
    for i,(r,q,_,_) in enumerate(frames):
        tau^=mul(r[1],sig);sig^=tops[i][1]
        tops[i]^=mul(q[:,None,:],tau)
    assert not sig.any()
    Y=mul(tau,b[0])[None,:,:]
    for i in reversed(range(8)):
        r,q,c,_=frames[i];equal(a,c)
        Y=mulM(Y,ds[i])^mulL(c[:,None,:],tops[i])
        a,b=expand(r,q,a,b,ds[i])
    equal(a,A);equal(b,B)
    v=mul(a,gamma);v[:-1]^=b;equal(v,V)
    back=np.empty_like(D);back[1::2]=sq[a];back[::2]=sq[v];equal(back,D)
    N=np.zeros_like(K)
    N[34]=sq[mul(s,H)];N[:34:2]=sq[Y[:,0]^mul(H,a[:17])];N[1::2]=sq[Y[:,1]]
    return N

terms=read(src/'tower_terms.json')['terms']
assert len(terms)==42
def bits(m):
    while m:
        v=m&-m;yield v.bit_length()-1;m^=v
def plane(v):return int.from_bytes(np.packbits(v.astype(np.uint8),bitorder='little').tobytes(),'little')
def packword(v):return [plane((v>>j)&1) for j in range(12)]
def packed(v):
    bb=np.packbits(((v[:,None,:]>>np.arange(12)[None,:,None])&1).astype(np.uint8),axis=-1,bitorder='little')
    return [[int.from_bytes(b.tobytes(),'little') for b in a] for a in bb]
def ax(u,w,k):
    for i,c in enumerate(u):
        for j in bits(gm(int(k),1<<i)):w[j]^=c
def dotbit(a,mask):return xor(a[j] for j in bits(mask))
def bitpick(a,masks):
    # First nonzero public bit selects an in-place pivot at bit 0.
    # Perform the same controlled CXs and swaps in reverse after the CCZ.
    p=np.asarray(masks,np.int32)
    assert p.all()
    swaps=[(i,plane((p&-p)==1<<i)) for i in range(1,12)]
    adds=[(i,plane(((p>>i)&1)&((p&-p)!=(1<<i)))) for i in range(1,12)]
    def switch():
        for i,k in swaps:
            z=k&(a[0]^a[i]);a[0]^=z;a[i]^=z
    def add():
        for i,k in adds:a[0]^=k&a[i]
    switch();add()
    def reverse():add();switch()
    return reverse
def and42(a,b,out):
    # Pivot both parities, fan out on the zero or dirty target by conjugation.
    for l,r,w in terms:
        i,*li=bits(l);j,*rj=bits(r);k,*wk=bits(w)
        for t in li:a[i]^=a[t]
        for t in rj:b[j]^=b[t]
        for t in wk:out[t]^=out[k]
        out[k]^=a[i]&b[j]
        for t in wk:out[t]^=out[k]
        for t in rj:b[j]^=b[t]
        for t in li:a[i]^=a[t]
def close42(a,b,out):
    # Each entry is an independent HMR coefficient. Correct only with masked CZ.
    errors=out.copy()
    for l,r,w in terms:
        e=dotbit(a,l)&dotbit(b,r)
        for t in bits(w):errors[t]^=e
    assert errors==[0]*12
    out[:]=[0]*12
    return 12
def phase_cell(d,v,mask,n):
    ones=(1<<n)-1
    rev=bitpick(v,mask)
    # Ordinary zero ladder, no closures. 12 negative controls, one selected bit.
    for k in range(12):d[k]^=ones
    pool=[0]*10
    for j in range(10):
        pool[j]^=(d[0] if j==0 else pool[j-1])&d[j+1]
    result=pool[9]&d[11]&v[0]
    for j in reversed(range(10)):
        debt=pool[j];pool[j]=0
        debt^=(d[0] if j==0 else pool[j-1])&d[j+1]
        assert not debt
    for k in range(12):d[k]^=ones
    rev()
    assert not any(pool)
    return result,10
def leading_trial(D,K,mask,x):
    # Input is the alternative post-jet port. Vbar=V+XP s gamma.
    A,V,s,ga,B=port(D)
    XP=np.r_[0,np.asarray(P,np.int32)][:,None]
    Vbar=B^mul(A[:17]^mul(s,XP[:17]),ga)
    expected=V^mul(XP,V[-1])
    equal(Vbar,expected[:-1]);assert not expected[-1].any()
    # Full endomorphism at all eight nodes, including the fused-return cell.
    for d in ds:equal(res(Vbar,d),res(V,d))
    n=len(s);a=packed(A);b=packed(Vbar);r=packword(ga);k=packed(K)
    base=a+b+[r]+k;assert len(base)==71
    saved=[word.copy() for word in base]
    u=[0]*12
    and42(a[-1],r,u);assert u==packword(V[-1])
    # At any x this folded root test is square-root D(x), up to a public basis.
    # The full set of views can equivalently be obtained by a linear XP fanout.
    def views():
        pw=1
        for j in range(18):
            ax(a[j],b[0],gm(int(root[x]),pw))
            if 0<j<17:ax(b[j],b[0],pw)
            pw=gm(pw,x)
        ax(u,b[0],gm(x,ge(P,x)))
        pw=x
        for j in range(1,35):
            ax(k[j],k[0],pw)
            pw=gm(pw,x)
    views()
    dx=ev(D,x);kx=ev(K,x)
    assert b[0]==packword(root[dx]) and k[0]==packword(kx)
    phase,signs=phase_cell(b[0],k[0],mask,n)
    parity=np.zeros(n,np.int32)
    for t in range(12):parity^=((kx&mask)>>t)&1
    assert phase==plane((dx==0)&(parity!=0))
    views()
    assert base==saved
    signs+=close42(a[-1],r,u)
    assert base==saved and not any(u) and signs==22
    # Return to the untouched remainder of fwalk. The same inverse debt
    # that arose before the border must reach the old scalar closure.
    equal(Vbar^mul(A[:17]^mul(s,XP[:17]),ga),B)
    equal(mul(I[s],V[-1]),ga)
    return dict(rows=n,root_hits=int((dx==0).sum()),phase_ones=phase.bit_count(),
                formal_signs=signs*n,nonzero_product_sign_columns=sum(bool(x) for x in packword(V[-1])),
                zero_gamma=int((ga==0).sum()))
def primitive_tests():
    v=np.arange(4095,dtype=np.int32)+1
    for j in range(12):
        y=packword(v*0+(1<<j));before=y.copy()
        undo=bitpick(y,v);assert y[0]==plane((v>>j)&1);undo();assert y==before
    xx=np.repeat(1<<np.arange(12),12);yy=np.tile(1<<np.arange(12),12)
    a=packword(xx);b=packword(yy);z=packword(xx*0)
    and42(a,b,z);assert z==packword(mul(xx,yy))
    close42(a,b,z);assert a==packword(xx) and b==packword(yy)
    # Test every zero-ladder input and both values of the effective payload.
    d=np.tile(line,2);v=np.repeat([0,1],4096);n=len(d)
    f=packword(d);g=packword(v)
    y,t=phase_cell(f,g,np.ones_like(d),n)
    assert y==1<<4096 and f==packword(d) and g==packword(v)
    return dict(bilinear_basis_pairs=144,mask_basis_pairs=4095*12,ladder_cases=n,
                independent_HMR_checks=12*144+t*n,errors=0)
def rmat(x):
    # One row per shot, leading constant 1, each 12-bit word padded to 16.
    a=np.ascontiguousarray(x.T,dtype='<u2')
    return rankbinary((int.from_bytes(row.tobytes(),'little')<<1)|1 for row in a)
def physical_ranks(D):
    frames,a,b,ok=walk(D);assert ok.all()
    A,V,s,ga,B=port(D)
    facts={'scanner':rmat(root[D]),'pre_border':rmat(np.vstack((ga,A,B)))}
    info=[ga[None,:]]
    for i,(r,q,c,_) in enumerate(frames):
        facts['C'+str(i)]=rmat(np.vstack(info+[r,c,B]))
        qstep,e,ok=step(B,c,ds[i]);assert ok.all();equal(qstep,q)
        info+=[r,q]
        if i==7:e=ev(B,1)[None,:]  # actual leaf keeps B(1), not e7
        facts['E'+str(i)]=rmat(np.vstack(info+[c,e]))
        A,B=c,e
    return dict(samples=D.shape[1],x=x0,augmented_ranks=facts,nominal_columns=433)


def sources():
    base=src/'stack'/'fixed_input'/'runs'/'20261118T033800Z-dqi-block-source'
    files=[src/q for q in ['chart63.py','polarized_gf16_kernels.py','stack_core.py','tower_terms.json',
        'trace_scan.py','dynamic55.py','leaf_schedule.py','transitions63.py','trace_plan.py']]
    files+=[base/q for q in ['quadratic.py','compact_finish.py','emit_finish_member.py','emit_source.py','emit_chain.py']]
    files+=[lab/'audit'/'intake.json',sc/'RESULTS.md',sc/'neon_chien'/'REPORT.md',sc/'astra_scan'/'REPORT.md']
    ledger=read(lab/'audit'/'intake.json')['VERIFIED']
    f=ledger['S3_static']['converter'];b=ledger['S3_static']['converter_return']
    assert f['scalar_c']==b['scalar_c']==42*2*72
    assert f['scalar_e']==b['scalar_e']==42*(63+15)
    assert f['outer']==3*42+57 and b['outer']==269
    assert f['border']==b['border']==1971
    assert ledger['stages_static']['chien']==11*4026
    return {str(p.relative_to(lab)).replace('\\','/'):digest(p) for p in files}
def data():
    fasta=sc/'tmp'/'native.npy'
    native=np.load(fasta,mmap_mode='r')
    def memhash(a):return hashlib.sha256(memoryview(a)).hexdigest()
    nh=memhash(native)
    assert nh==read(sc/'receipts'/'native.json')['VERIFIED']['sha256']
    info=read(ref9/'receipts'/'terminal35.json')['VERIFIED']
    path=ref9/'tmp'/'terminal35-u16.bin'
    assert digest(path)==info['fixture_sha256']
    alt=np.memmap(path,mode='r',dtype='<u2',shape=(103078,106))
    return native,alt,{'native_body':nh,'R9_file':info['fixture_sha256']}
def process():
    native,alt,sha=data()
    assert native.shape==(102414,71) and not native.flags.writeable and not alt.flags.writeable
    table={};hits=[]
    for group,n in [('historical',14),('directed',664),('weighted',102400)]:
        rec=Counter();hh=hashlib.sha256()
        for start in range(0,n,4096):
            end=min(n,start+4096)
            if group=='directed':
                r=alt[14+start:14+end].T.astype(np.int32)
                D=r[:36];Y=r[71:]
                # D* may contain a multiple zero, so it is not the native S3 input.
                # This is a separate endpoint test; transform its supplied K into
                # P^2 K mod D* only here. No invented answer on a singular path.
                K=trimprod(prod(Y,squared_P),D)
                yy=trimprod(prod(deriv(D),Y),D)
                _,_,_,ok=walk(D)
                rec['inherited_singular']=int((~ok).sum())
                if ok.any():
                    y=forward(D[:,ok],yy[:,ok]);equal(y,K[:,ok])
                    equal(backward(D[:,ok],y),yy[:,ok])
                rec['regular_word_roundtrips']+=int(ok.sum())
            else:
                j=102400 if group=='historical' else 0
                t=native[start+j:end+j].T.astype(np.int32)
                D,N=t[:36],t[36:]
                K=forward(D,N)
                equal(backward(D,K),N);rec['regular_word_roundtrips']+=end-start
                if group=='weighted':
                    ix=np.flatnonzero(ev(D,x0)==0)
                    hits.append(D[:,ix].copy())
            masks=1+(np.arange(start,end,dtype=np.int32)*137+17)%4095
            v=leading_trial(D,K,masks,x0)
            rec['nonzero_product_sign_columns_max']=max(v.pop('nonzero_product_sign_columns'),rec['nonzero_product_sign_columns_max'])
            rec.update(v)
            hh.update(np.ascontiguousarray(np.vstack([D,K]).T,dtype='<u2').tobytes())
            if group=='weighted' and start%20480==0:print('WEIGHTED',end,flush=True)
        assert rec['rows']==n and rec['formal_signs']==22*n
        table[group]=dict(rec,d_k_sha256=hh.hexdigest(),errors=0)
        print(group,table[group],flush=True)
    ranks=physical_ranks(np.hstack(hits))
    omissions=one_at_a_time(np.hstack(hits))
    print("RANK",ranks,flush=True)
    return dict(data_hashes=sha,cohorts=table,physical=ranks,single_write_ranks=omissions)


def one_at_a_time(D):
    # Independent check on native root fibres. The altered value is still
    # consumed by every restoring ancestor, never spliced back to the oracle.
    A,V,s,ga,B=port(D);frames,_,_,ok=walk(D);assert ok.all()
    b=B;children=[]
    for i,(_,_,c,_) in enumerate(frames):
        _,b,ok=step(b,c,ds[i]);assert ok.all();children.append(b)
    ranks={};observable=0
    assert not ev(D,x0).any()
    for kind,i,j in cut_sites():
        if kind=='G':
            da=np.zeros_like(A);dv=np.zeros_like(V)
            dv[j]=mul(ga,A[j]) if j<17 else ga^V[17]
        else:
            t,w=isolate(kind,i,j,1)
            shape=np.asarray(pm(t,w),np.int32)[:,None]
            a,b=(A,B) if not i else (frames[i-1][2],children[i-1])
            r,q,c,_=frames[i];d=ds[i]
            target,other,ratio=(a,b,r) if kind=='C' else (b,c,q)
            if j<0:cost=res(target,d)[j+2]^ratio[j+2]
            else:cost=mul(ev(ratio,pts[j]),ev(other,pts[j]))
            lost=mul(shape,cost)
            if kind=='C':da,db=lost,np.zeros_like(b)
            else:da,db=mulL(lost,r),lost
            for k in reversed(range(i)):
                rr,qq,_,_=frames[k]
                da,db=expand(rr,qq,da,db,ds[k])
            dv=mul(ga,da);dv[:-1]^=db
        altered=np.vstack((A^da,V^dv))
        n=rmat(altered)
        ranks[f'{kind}{i}:{j}']=n
        observable+=int(np.sum((ev(dv,x0)^mul(root[x0],ev(da,x0)))!=0))
    return dict(cases=len(ranks),rank_histogram=dict(Counter(ranks.values())),
                raw_mask_test_changed=observable,by_site=ranks)
def forecast():
    c=[42*(16-2*i) for i in range(8)]
    e=[42*(15-2*i) for i in range(7)]+[0]
    one=sum(c)+sum(e);assert one==5670
    cells=4026;grant=2*one-5376
    assert grant==5964 and grant//42==142
    return dict(build=False,net_saving=None,new_score=None,
        goal_T=5376,both_CE_replacement_ceiling_T=grant,
        retaining_one_CE_direction_leaves_T=grant-one,
        both_CE_replacement_num_42T_products=grant//42,
        if_contracting_all_18128_T_including_ratios_and_border_ceiling=18128-5376,
        gamma_only=dict(forward_before=42,return_before=99,forward_hold=42,return_hold=0,
            reason='Retarget the pending mask of 1/s directly to the existing final scalar closure.',
            scan_CRT_extra_including_clean_ladder=22,ordinary_scan_peak_Q=887,with_2_lanes_Q=889,
            with_original_14_lanes_Q=901,unmodified_jets_peak_Q=889,
            all_active_original_scan_charged_T=cells*11-259,
            all_active_ordinary_scan_T=cells*11,all_active_ordinary_extra_T_including_scalar=259-99,
            break_even_required_closures=160,strict_required_closures=161,
            max_local_closures_2_lanes=(2*(cells-1))//106,
            min_lanes_for_strict_in_local_model=(161*106+cells-2)//(cells-1),
            inactive_formula='For original zero-column rank r, need >160-r new closures to improve, no other cost.',
            other_retention='Keeping the missing gamma*A16 product alone avoids only the 42 T on return.',
            limits='No native inverse or full scan is replaced. Peak of an unchanged surrounding stage is inherited.'),
        limits=['No fully composed circuit, score, build or verifier.', 'A regular algebraic S3 pencil need not be a reachable split RS locator.',
                'Fixed-mask degree obstruction only for affine locator access, bijective payload, and degree <=13 phase including all retained scan information.',
                'Empirical binary ranks concern native samples on a fixed root fibre and the reported exposed words only.'])
def main():
    ver=dict(license='Apache-2.0',source_sha256=sources(),quadratic_constants=ds,
             rational_points=pts,P=P,fixed_probe=x0,primitive=primitive_tests(),
             archived=dict(C_one=3024,E_one=2646,CE_one=5670,CE_two=11340,
                border_low_two=1428,nominal_E_pair_without_leaf_fusion=5376,
                leaf_pair_not_in_E=84,ratio_partition_two=5360,conditional_slice_total=18128),
             lowered=dict(occupied=865,clean=22,peak=887,one_active_point_T=11,
                make_s_gamma_T=42,return_T=0,formal_HMR_per_lane=22,
                gates='Isolated post-jet XR payload and root view at x=9 with a public nonzero mask; no closure. Full word roundtrip separately.',
                matrix='CRT nullspace cofactor XP; F-linear involution on low coefficients.'),
             trials=process())
    ver['pencils']=pencils()
    pr=forecast()
    hand=dict(build=False,net_saving=None,license='Apache-2.0',
        scope='Far end of S3 at #76, public fixed RS decoder. Local check only.',
        result='185 word coordinates obstructed for affine deletion with arbitrary reversible payload and degree-13 phase on the regular word domain.',
        certificate= {k:v for k,v in ver['pencils'].items() if k!='certificates'},
        real=ver['trials']['physical'],single_write_histogram=ver['trials']['single_write_ranks']['rank_histogram'],
        tests=ver['trials']['cohorts'],lowered=ver['lowered'],
        replacement_ceiling_T=5964,other_route=pr['gamma_only'],
        next='Find an across-point phase of degree above 13 on the pencil, or a compressed nonlinear lift. In the 11340-T window keep both directions at <=5964 T.',
        limits=pr['limits'])
    for filename,out in [('receipt.json',dict(VERIFIED=ver,PROJECTED=pr)),('handoff.json',hand)]:
        (here/filename).write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    print("VERIFIED",hand['certificate'],hand['single_write_histogram'],flush=True)
if __name__=='__main__':main()

