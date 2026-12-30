# SPDX-License-Identifier: Apache-2.0
r"""R29. Reversible triple column on the fixed public DQI RS benchmark.
Modified from R28 max_jumps/check.py (Apache-2.0, SHA in REPORT.md):
field primitives, independent fixture oracle, tensors, HMR simulator,
bounded scratch ANDs, divider, split and interpolation. Replaced the whole
control schedule, arithmetic and runner. No past program is executed.
Run only as python -I -B ..\guard.py check.py from the assigned folder.
"""
from pathlib import Path
from collections import Counter
from functools import cache, reduce
from operator import xor
from hashlib import sha256
import json
import numpy as np

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
def root(i): return LAB / ('free_width_arch_%02d' % i)
def rec(i, k): return json.loads((root(i)/'receipts'/(k+'.json')).read_text('utf-8-sig'))['VERIFIED']
def sha(a): return sha256(np.ascontiguousarray(a, dtype='<u2')).hexdigest()
def zeros(*shape): return np.zeros(shape, np.int32)
def eq(x,y): assert np.array_equal(x,y), (x.shape,y.shape,np.argwhere(x!=y)[:3])
def red(seq): return reduce(xor,seq,0)
@cache
def bits(x): return tuple(i for i in range(int(x).bit_length()) if x>>i&1)

# source76/chart63.py, R13/placed.py. Physical coordinate in the base field.
def pm(a,b,p=0x1053):
    x=0
    while b:
        if b&1:x^=a
        a<<=1
        if a>=1<<(p.bit_length()-1):a^=p
        b>>=1
    return x

def power(x,n,f=pm):
    v=1
    while n:
        if n&1:v=f(v,x)
        x=f(x,x);n>>=1
    return v

def logs():
    for g in range(2,4096):
        if all(power(g,4095//k)!=1 for k in (3,5,7,13)):break
    e=zeros(8192);l=zeros(4096);v=1
    for i in range(4095):
        e[i]=v;l[v]=i;v=pm(v,g)
    assert len(set(e[:4095]))==4095
    e[4095:8190]=e[:4095]
    return e,l
EXP,LOG=logs()
def mul(x,y):return np.where((x!=0)&(y!=0),EXP[LOG[x]+LOG[y]],np.int32(0))
INV=EXP[4095-LOG];INV[0]=0
K=2048
kap=mul(K,np.arange(4096))
sqtab=mul(np.arange(4096),np.arange(4096))

# R13 odd.py and placed.py. Here the word oracle uses the two residuals U,V
# directly, without F or G. This is offline fixture generation only.
def timesq(a,j=1):
    for _ in range(j):
        z=zeros(len(a)+2,a.shape[-1]);z[:-2]^=kap[a];z[1:-1]^=a;z[2:]^=a;a=z
    return a
def qgrid(a):
    t=a.copy()
    for lo in range(0,len(a)-2,2):
        for i in range(len(a)-1,lo+1,-1):
            t[i-2]^=kap[t[i]];t[i-1]^=t[i]
    return t
def prod(a,b):
    if len(a)>len(b):a,b=b,a
    z=zeros(len(a)+len(b)-1,max(a.shape[-1],b.shape[-1]))
    for j,x in enumerate(a):z[j:j+len(b)]^=mul(x,b)
    return z
def digmul(x,y):
    a,b=x;c,d=y
    ac=mul(a,c)
    return np.stack((ac^kap[mul(b,d)],ac^mul(a^b,c^d)))
def diginv(x):
    a,b=x
    n=sqtab[a]^mul(a,b)^kap[sqtab[b]]
    assert n.all()
    return mul(np.stack((a^b,b)),INV[n])
def first(m):
    return np.where(m.any(0),m.argmax(0),len(m))
def groups(x):
    for k in np.unique(x):yield int(k),np.flatnonzero(x==k)
def qpow35():return timesq(np.ones((1,1),np.int32),35)[:,0]
def extract(s):
    n=s.shape[1];p=qpow35()
    H=zeros(70,n)
    for i,a in enumerate(p):
        if a and i:H[:i]^=mul(a,s[i-1::-1])
    U=qgrid(H).reshape(35,2,n);V=zeros(35,2,n);V[0,0]=1
    T=zeros(35,2,n);pos=zeros(n);hist=Counter()
    for i in range(35):
        L=35-i;ids=np.flatnonzero(pos==i)
        if not len(ids):continue
        for e,loc in groups(first(U[:L,:,ids].any(1))):
            if e==L:continue
            k=ids[loc];r=e+1;h=2*e+1;assert h<=L
            W=U[e:L,:,k];b=V[:L-e,:,k].copy()
            inv=diginv(W[0])
            for j in range(r):
                d=digmul(b[j],inv);T[i+e+j,:,k]=d.T
                b[j:]^=digmul(W[:len(b)-j].transpose(1,0,2),d[:,None]).transpose(1,0,2)
                b[j+1:,0]^=mul(W[:len(b)-j-1,1],d[1])
                assert not b[j].any()
            U[:L-h,:,k]=b[r:];V[:L-h,:,k]=W[:L-h]
            hist[h]+=len(k);pos[k]+=h
    return T,H,pos,hist

def oracle(T):
    # Independent collapsed M(d,e), never calling the gate recurrence.
    n=T.shape[-1];pos=zeros(n);end=zeros(35,n);zipT=zeros(35,2,n)
    for i in range(35):
        ids=np.flatnonzero(pos==i)
        if len(ids):
            for e,loc in groups(first(T[i:,:,ids].any(1))):
                if e==35-i:continue
                k=ids[loc];j=i+2*e;assert j<35
                end[j,k]=e+1;pos[k]=j+1
                zipT[i:j+1:2,:,k]=T[i+e:j+1,:,k]
    a=np.flatnonzero(pos>0)
    assert (end[pos[a]-1,a]>0).all()
    D=zeros(36,n);A=zeros(35,n);D[35-pos,np.arange(n)]=1
    for j in reversed(range(35)):
        for r,k in groups(end[j]):
            if not r:continue
            e=r-1;m=34-j
            digit=T[j-e:j+1,:,k];d=digit[-1]
            for u in digit[-2::-1]:
                d=timesq(d);d[:2]^=u
            f=D[:m+1,k];g=A[:m,k]
            D[:m+2*r,k]=timesq(g,r)^prod(f,d)
            A[:m+2*r-1,k]=timesq(f,e)
    return zipT,np.vstack((D,A)),pos,end

def moments(x,v):
    x=np.asarray(x,np.int32);v=np.asarray(v,np.int32)
    a=zeros(70,v.shape[1])
    for i in range(70):
        v=mul(x,v);a[i]=np.bitwise_xor.reduce(v,axis=0)
    return a.T
def collision():
    # Two genuine RS supports with identical interleaving and distinct h.
    # D2=q+A, D4=q^2+A, common A=a+bX. Both derivatives are constants.
    x=np.arange(1,4096,dtype=np.int32);q=sqtab[x]^x^K
    for b in range(2,4096):
        w=mul(b,x);l=q^w;u=sqtab[q]^w
        z=np.flatnonzero((np.bincount(l,minlength=4096)==2)&(np.bincount(u,minlength=4096)==4))
        if len(z):break
    assert len(z)
    a=int(z[0]);rows=[];cases=[]
    for p,d in [(l,1^b),(u,b)]:
        roots=x[p==a];den=[pm(pm(i,d),power(pm(i,i)^i^K,35)) for i in roots.tolist()]
        amp=mul(mul(b,roots)^a,INV[den]);assert amp.all()
        rows.append(moments(roots[:,None],amp[:,None])[:,::-1])
        cases.append(dict(length=len(roots),z=roots.tolist(),reversed_amplitudes=amp.tolist()))
    batch=np.vstack(rows)
    t,_,m,_=extract(batch[:,::-1].T);z,y,pos,_=oracle(t)
    eq(z[:,:,0],z[:,:,1]);eq(m,np.array([2,4]));eq(pos,m)
    assert np.any(y[:,0]!=y[:,1]) and not t[3,:,1].any()
    return batch,dict(d0=1,A=[a,b],common_interleaved_sha=sha(z[:,:,0]),
            raw_tape_sha=[sha(t[:,:,i]) for i in (0,1)],examples=cases)

def artificial(cap):
    # Structural tests only. Every placement and adjacent pairs, including
    # zero high coefficients, multiple zero separators, X-only and unit data.
    rng=np.random.default_rng(763028+cap)
    cases=[]
    for m in range(36):
        cases.append([1]*m)
        for e in range(1,cap+1):
            h=2*e+1
            if h<=m:
                for j in sorted({0,(m-h)//2,m-h}):cases.append([1]*j+[h]+[1]*(m-h-j))
            if h+3<=m:cases.append([3,h]+[1]*(m-h-3))
    for e in range(1,cap+1):
        for w in range(1,cap+1):
            if 2*(e+w)+2<=35:cases.append([2*e+1,2*w+1])
    for _ in range(1500):
        m=int(rng.integers(1,36));c=[]
        while m:
            h=2*int(rng.integers(0,min((m-1)//2,cap)+1))+1
            c.append(h);m-=h
        cases.append(c)
    n=len(cases);a=zeros(35,2,n)
    for col,c in enumerate(cases):
        j=0
        for h in c:
            e=h//2
            y=rng.integers(0,4096,(e+1,2),dtype=np.int32)
            y[~rng.integers(0,2,e+1).astype(bool)]=0
            if col%3==0:y[:]=0
            if not y[0].any():y[0,col%2]=1
            if j+h==sum(c) and not y[-1,1]:y[-1,1]=1
            a[j+e:j+h,:,col]=y;j+=h
    return a

# Base multiplication tensors. For GF(64) use 5 evaluations over GF(4).
# For GF(4096) use 5 over GF(4) and 3 over GF(16), as in source76/tensor.py.
# For F_q use 11 evaluations over GF(16) (R12/chair/digit.py). Independently
# solve for the output forms and verify each pair of input basis bits.
def em(a,b):
    x,y=a&4095,a>>12;u,v=b&4095,b>>12
    return (pm(x,u)^pm(K,pm(y,v)))|((pm(x,v)^pm(y,u^v))<<12)
def binary_basis(columns):
    piv={}
    for i,c in enumerate(columns):
        v=1<<i
        while c:
            p=c.bit_length()-1
            if p not in piv:piv[p]=(c,v);break
            w,r=piv[p];c^=w;v^=r
        assert c
    def solve(x):
        a=0
        while x:
            u,r=piv[x.bit_length()-1];x^=u;a^=r
        return a
    return solve
def apply(cols,x):return red(cols[k] for k in bits(x))
def fm3(a,b):return pm(a,b,11)
def fm6(a,b):return pm(a,b,67)
def embedding(n,mul0,poly):
    # Polynomial subfield root.
    r=next(x for x in range(2,1<<n) if red(power(x,i,mul0) for i in bits(poly))==0)
    return [power(r,i,mul0) for i in range(poly.bit_length()-1)]
def base_forms(n):
    if n==3:return [1,2,4,3,5,6]
    large=n==24;small=4 if large else 2
    mul0=fm6 if n==6 else pm if n==12 else em
    o=embedding(12 if large else n,pm if large else mul0,19 if large else 7)
    d=n//small
    t=4096 if large else 2
    cv=binary_basis([mul0(power(t,i,mul0),v) for i in range(d) for v in o])
    def ev(k,degree,x):
        if x is None:return k>>((d-1)*small)
        v=0
        for i in reversed(range(d)):
            a=(k>>(small*i))&((1<<small)-1)
            if small==2 and degree==4:a=(a&1)^(6 if a&2 else 0)
            v=pm(v,x,7 if degree==2 else 19)^a
        return v
    places=[(4,x) for x in range(11)] if large else [(2,x) for x in (0,1,2,3,None)]
    if n==12:places.extend((4,x) for x in (2,4,8))
    forms=[]
    for degree,x in places:
        cols=[ev(cv(1<<j),degree,x) for j in range(n)]
        if degree==4:
            # Convert GF(16) evaluation to the GF(4) quadratic basis.
            b=binary_basis([1,6,2,pm(2,6,19)])
            cols=[b(c) for c in cols]
        masks=[1,2,3] if degree==2 else [i^(i<<2 if j&2 else 0) if j&1 else i<<2 for i in (1,2,3) for j in (1,2,3)]
        for m in masks:forms.append(sum(((c&m).bit_count()%2)<<j for j,c in enumerate(cols)))
    return forms

@cache
def tensor(n):
    f=base_forms(n);op={3:fm3,6:fm6,12:pm,24:em}[n]
    assert len(f)=={3:6,6:15,12:42,24:99}[n]
    cols=[sum(((a>>i)&1)<<k for k,a in enumerate(f)) for i in range(n)]
    piv={}
    for i in range(n):
        for j in range(n):
            x=cols[i]&cols[j];v=op(1<<i,1<<j)
            while x:
                k=x.bit_length()-1
                if k not in piv:piv[k]=x,v;break
                u,w=piv[k];x^=u;v^=w
            assert x or not v
    out=[]
    for k in range(len(f)):
        x,v=piv.get(k,(1<<k,0))
        out.append(v^apply(out,x^(1<<k)))
    assert all(out)
    for i in range(n):
        for j in range(n):assert apply(out,cols[i]&cols[j])==op(1<<i,1<<j)
    return tuple((bits(a),bits(b)) for a,b in zip(f,out))

# Field tower choices for the 24-bit reciprocal (R11/max_pair24).
@cache
def tower(n):
    op,small,poly=(pm,fm6,67) if n==12 else (fm6,fm3,11)
    k=n//2
    E=embedding(n,op,poly)
    for b in range(2,1<<n):
        if power(b,1<<k,op)^b==1:break
    else:raise AssertionError
    delta=next(d for d in range(1<<k) if apply(E,d)==op(b,b)^b)
    base=E+[op(e,b) for e in E]
    back=binary_basis(base)
    return tuple(back(1<<j) for j in range(n)),tuple(base),delta
@cache
def inv3anf():
    a=[power(i,6,fm3) for i in range(8)]
    for b in [1,2,4]:
        for i in range(8):
            if i&b:a[i]^=a[i^b]
    assert a[7]==a[0]==0
    return [(bits(i),bits(v)) for i,v in enumerate(a) if v]


# Bit planes, one symbolic sign per HMR. Linear CNOT networks are composed in
# place in the simulator, with zero retained wires. A rank-one update is one
# CCX conjugated by parity changes and a target fanout (source76 convention).
def pack(a):
    return [int.from_bytes(np.packbits((x>>i)&1,bitorder="little"),"little")
            for x in a.T for i in range(12)]
def flat(w):return [v for u in w for v in u]
def planes(x,idx):return red(x[i] for i in idx)
def linear(x,cols):
    return [red(a for a,k in zip(x,cols) if k>>j&1) for j in range(len(x))]
@cache
def cols12(c):return tuple(pm(1<<j,c) for j in range(12))
def fields(x,y):
    # Parity network temporarily changes the pivot wires and undoes them.
    n=len(x);assert len(y)==n
    z=[0]*n
    for a,d in tensor(n):
        p=planes(x,a)&planes(y,a)
        for i in d:z[i]^=p
    return z
def scale(x,c):
    return x if c==1 else linear(x,cols12(c))
def unit3(x):
    z=[0]*3
    for a,b in inv3anf():
        p=reduce(int.__and__,[x[i] for i in a])
        for j in b:z[j]^=p
    return z

class Sim:
    def __init__(self,a,budget):
        self.n=len(a);self.one=(1<<self.n)-1
        self.v=pack(a)+[0]*(budget-840);self.cap=budget
        self.spare=set(range(840,budget));self.peak=840;self.localpeak=840
        self.T=0;self.H=0;self.open=0;self.pairs=0;self.phase=0
        self.count=Counter();self.stage='';self.maxopen=0;self.deferred={}
    @property
    def live(self):return self.cap-len(self.spare)
    def alloc(self,n):
        assert len(self.spare)>=n,(self.stage,self.live,n)
        a=[self.spare.pop() for _ in range(n)]
        assert all(not self.v[i] for i in a)
        self.peak=max(self.peak,self.live);self.localpeak=max(self.localpeak,self.live)
        return a
    def new(self):return self.alloc(1)[0]
    def release(self,x):
        for i in x:
            assert not self.v[i] and i not in self.spare,(self.stage,i)
            self.spare.add(i)
    def get(self,x):return [self.v[i] for i in x]
    def set(self,x,val):
        for i,v in zip(x,val,strict=True):self.v[i]=v
    def add(self,x,val):
        for i,v in zip(x,val,strict=True):self.v[i]^=v
    def charge(self,n):
        self.T+=n;self.count[self.stage]+=n
    def x(self,u):self.v[u]^=self.one
    def cx(self,u,v):
        assert u!=v;self.v[v]^=self.v[u]
    def ccx(self,u,v,t):
        assert u!=v and u!=t and v!=t
        self.v[t]^=self.v[u]&self.v[v];self.charge(1)
    def swap(self,a,b):
        for u,v in zip(a,b,strict=True):
            assert u!=v;self.v[u],self.v[v]=self.v[v],self.v[u]
    def cswap(self,c,x,y):
        for u,v in zip(x,y,strict=True):
            self.cx(u,v);self.ccx(c,v,u);self.cx(u,v)
    def hmr(self,x):
        a=self.get(x);self.set(x,[0]*len(x));self.release(x)
        self.H+=len(a);self.open+=len(a);self.maxopen=max(self.maxopen,self.open)
        return a
    def pay(self,a,w):
        # Z_IF and CZ_IF coefficients, i.e. every sign individually.
        assert len(a)==len(w) and a==w,(self.stage,self.H,self.T)
        self.pairs+=len(a)*self.n;self.open-=len(a)
        assert self.open>=0
        a.clear()
    def probe(self,reg,want):
        expected=pack(want)
        assert self.get(flat(reg))==expected
        x=flat(reg);assert len(x)==len(set(x))==852 and not self.spare.intersection(x)
        for i in range(0,len(x),5):
            self.phase^=self.v[x[i]]&self.v[x[(i+127)%852]]
        ref=red(expected[i]&expected[(i+127)%852] for i in range(0,852,5))
        assert ref==self.phase
        return ref
    def conj(self,x,enc):
        src=self.get(x)
        self.set(x,linear(src,tower(len(x))[int(not enc)]))
    def product(self,x,y,z):
        assert len(x)==len(y)==len(z)
        assert not (set(x)&set(y) or set(x)&set(z) or set(y)&set(z))
        self.add(z,fields(self.get(x),self.get(y)));self.charge(len(tensor(len(x))))

def conjunction(s,a,t,observe=None):
    # Bounded-scratch split (R24/neon_compat). Each internal AND erases
    # immediately with an HMR controlled-Z correction on the same pair.
    n=len(a)
    if n==1:s.cx(a[0],t);return
    if n==2:
        if observe is not None:observe(a[0])
        s.ccx(a[0],a[1],t);return
    f=len(s.spare)
    if n-2>f:
        assert f>=1,(n,f)
        k=partition(n,f)[1]
        q=s.new();conjunction(s,a[:k],q)
        conjunction(s,[q]+a[k:],t,observe)
        conjunction(s,a[:k],q);s.release([q]);return
    st=[];p=a[0]
    for x in a[1:-1]:
        v=s.new();s.ccx(p,x,v);st.append((p,x,v));p=v
    if observe is not None:observe(p)
    s.ccx(p,a[-1],t)
    for u,v,w in reversed(st):
        s.pay(s.hmr([w]),[s.v[u]&s.v[v]])
@cache
def partition(n,f):
    if n<=f+2:return n-1,None
    if f<1 or n>1+2**f:return 10**9,None
    # Split into a prefix, a suffix and a second evaluation of the prefix.
    # Limit large instances to a few near-even public cuts.
    cuts=range(2,n) if n<50 else sorted({(n+1)//2,(n+2)//2,max(2,f+1),max(2,n//4),max(2,n//8)})
    return min((2*partition(k,f-1)[0]+partition(n-k+1,f-1)[0],k) for k in cuts)
def zero(s,a,t,c=()):
    for q in a:s.x(q)
    conjunction(s,list(c)+a,t)
    for q in a:s.x(q)

# R11/max_pair24 reciprocal. N12 -> N6 -> N3 -> 1/N3 -> 1/N6 -> 1/N12.
# The HMR debts are paid from fresh live data on the reverse chain.
@cache
def sqcols(k,delta):
    f={3:fm3,6:fm6,12:pm}[k]
    return tuple(f(delta,f(1<<i,1<<i)) for i in range(k))
def norm_form(s,x):
    k=len(x)//2;c=K if k==12 else tower(2*k)[2]
    a=s.get(x[:k]);b=s.get(x[k:])
    p=fields(a,b)
    return [u^v^w for u,v,w in zip(p,linear(a,sqcols(k,1)),linear(b,sqcols(k,c)))]
def norm(s,x):
    y=s.alloc(len(x)//2);s.add(y,norm_form(s,x));s.charge(len(tensor(len(y))))
    return y
def cut(s,x,recip):
    k=len(recip);a,b=x[:k],x[k:];assert len(b)==k
    s.add(a,s.get(b))
    left=s.alloc(k);s.product(a,recip,left);m=s.hmr(a)
    right=s.alloc(k);s.product(b,recip,right);m+=s.hmr(b)
    return left+right,m
def bar(x):
    k=len(x)//2
    return [a^b for a,b in zip(x[:k],x[k:])]+x[k:]
def sign_inv(s,x,t):
    v=bar(s.get(x));k=len(t)
    return fields(v[:k],s.get(t))+fields(v[k:],s.get(t))
def divide(s,c,d):
    old=s.T
    z=s.alloc(24);s.add(z,fields(bar(s.get(c)),s.get(d)));s.charge(99)
    s.swap(z,d);m=s.hmr(z)
    n=norm(s,c);s.conj(n,True)
    t=norm(s,n);s.conj(t,True)
    e=norm(s,t);q=s.alloc(3);s.add(q,unit3(s.get(e)));s.charge(3)
    s.pay(s.hmr(e),norm_form(s,t))
    u,dt=cut(s,t,q);s.pay(s.hmr(q),norm_form(s,u));s.conj(u,False)
    p,dn=cut(s,n,u);s.pay(s.hmr(u),norm_form(s,p));s.conj(p,False)
    scales=[]
    for a in (d[:12],d[12:]):
        z=s.alloc(12);s.product(a,p,z);s.swap(z,a);scales.append((s.hmr(z),a))
    s.pay(m,fields(s.get(c),s.get(d)))
    s.conj(p,True);u=norm(s,p);dp=s.hmr(p)
    n=norm(s,c)
    for marks,a in scales:s.pay(marks,fields(s.get(n),s.get(a)))
    s.conj(n,True);s.pay(dn,bar(s.get(n)));s.pay(dp,sign_inv(s,n,u))
    s.conj(u,True);du=s.hmr(u)
    t=norm(s,n);s.conj(t,True);s.pay(dt,bar(s.get(t)))
    e=norm(s,t);q=s.alloc(3);s.add(q,unit3(s.get(e)));s.charge(3)
    s.pay(du,sign_inv(s,t,q));s.pay(s.hmr(q),unit3(s.get(e)))
    s.pay(s.hmr(e),norm_form(s,t));s.conj(t,False)
    s.pay(s.hmr(t),norm_form(s,n));s.conj(n,False);s.pay(s.hmr(n),norm_form(s,c))
    assert s.T-old==372,s.T-old


def greater(s,h,t,q):
    # q ^= h > t. Terms for first differing bit are mutually exclusive.
    for i in range(len(h)):
        if t>>i&1:continue
        zeros=[h[j] for j in range(i+1,len(h)) if not t>>j&1]
        for j in zeros:s.x(j)
        conjunction(s,h[i:],q)
        for j in zeros:s.x(j)

# R13 first_column.py: interpolation in the ordinary X basis. Rebuild the
# quotient from r points after removing the remainder. Linear gates implemented
# below have no scratch. In particular evaluation uses the constant term as
# pivot. Fanout to a column uses one nonzero entry as reversible target.
def split(s,b,back=False):
    for i in (range(2,len(b)) if back else range(len(b)-1,1,-1)):
        z=s.get(b[i]);s.add(b[i-1],z);s.add(b[i-2],scale(z,K))
@cache
def table(n):
    v=np.array([[power(i,j) for j in range(n)] for i in range(n)],dtype=np.int32)
    a=np.hstack((v,np.eye(n,dtype=np.int32)))
    for i in range(n):
        j=i+int(np.flatnonzero(a[i:,i])[0])
        a[[i,j]]=a[[j,i]]
        a[i]=mul(a[i],INV[a[i,i]])
        b=a[:,i:i+1].copy();b[i]=0
        a^=mul(b,a[i])
    eq(a[:,:n],np.eye(n))
    w=a[:,n:]
    den=INV[sqtab[:n]^np.arange(n)^K]
    return v.tolist(),w.T.tolist(),mul(w,den).T.tolist()
@cache
def adjustment(n):
    a=table(n)[2]
    return [(red(row),red(pm(k,v) for k,v in enumerate(row))) for row in zip(*a)]
def negative():
    # A sign on a nonconstant branch cannot be silently omitted.
    a=zeros(4,70);a[:,0]=np.array([0,1,2,3])
    s=Sim(a,880);t=s.new();s.ccx(0,1,t);m=s.hmr([t])
    try:s.pay(m,[0])
    except AssertionError:pass
    else:raise AssertionError('missing CZ not detected')
    s.pay(m,[s.v[0]&s.v[1]])
    assert s.open==0 and s.live==840
    return True


# R24 neon_compat family rebuilt in physical coordinates. R28 conjugates
# these coefficients, without replacing the public first quadratic.
def trace(x):
    a=0
    for _ in range(12):a^=x;x=pm(x,x)
    assert a in (0,1)
    return a
@cache
def family():
    sub=[x for x in range(4096) if power(x,64)==x]
    s4=[x for x in sub if power(x,4)==x]
    s8=[x for x in sub if power(x,8)==x]
    y=next(x for x in sub if x not in s8)
    coset=lambda c:min(c^t for t in sub)
    invalid={coset(c) for c in (3092,4045,4033,3890,2089,3639,3133,2502)}
    seeds=sorted({coset(c) for c in range(4096) if trace(c)}-invalid)
    groups=tuple(tuple(s^v for v in group) for s,group in
                 zip(seeds,([0],[0,1],s4,s8,s8+[x^y for x in s8])))
    assert len(set(flat(groups)))==31 and groups[0]==(K,)
    assert all(trace(c)==1 and pm(c,c)!=K for c in flat(groups))
    return groups
@cache
def padding(h,twisted):
    a=np.array([0,1] if h&1 else [1],np.int32)[:,None]
    for j,roots in enumerate(family(),1):
        if h>>j&1:
            for c in roots:a=prod(a,np.array([c,1,1],np.int32)[:,None])
    if twisted:a=sqtab[a]
    assert len(a)==h+1 and a[-1,0]==1
    return tuple(map(int,a[:,0]))
sqrt=np.argsort(sqtab).astype(np.int32)
assert sqrt[K]==2464
def oracle_pad(y,m):
    out=zeros(*y.shape)
    for h,k in groups(35-m):
        assert not y[:h,k].any() and not y[36:36+h,k].any()
        a=np.array(padding(h,False),np.int32)[:,None]
        out[:36,k]=prod(a,sqrt[y[h:36,k]])
        if h<35:out[36:,k]=prod(a,sqrt[y[36+h:,k]])
    return out

# A basis change on a single word, with no logical scratch.
def frobenius(s,reg,back):
    tab=sqtab if back else sqrt
    cols=tuple(int(tab[1<<i]) for i in range(12))
    binary_basis(cols)
    for x in reg:s.set(x,linear(s.get(x),cols))
def add_idle(s,x,c):
    for w,a in zip(x,padding(len(x)-1,True),strict=True):
        for j in bits(a):s.cx(c,w[j])
def residue(s,f,c,back=False):
    for j in (range(2,len(f)) if back else range(len(f)-1,1,-1)):
        s.add(f[j-1],s.get(f[j]));s.add(f[j-2],scale(s.get(f[j]),c))

def signature(s,f,g,B):
    # For B<35 we need the COMMON divisors: a single partial row can have
    # incidental quadratic factors. Unimodularity away from q makes the
    # common divisor exact even in the middle of a triple.
    e=[]
    for j in range(B.bit_length()):
        if not j:ctrl=f[0]+g[0]
        else:
            c=pm(family()[j-1][0],family()[j-1][0])
            for row in (f,g):residue(s,row,c)
            ctrl=flat(f[:2]+g[:2])
        t=s.new();zero(s,ctrl,t);e.append(t)
        if j:
            for row in (f,g):residue(s,row,c,True)
    return e

# Reversible zipper and six-clock windows. Raw grammar is N or 0 N any,
# followed by a zero suffix. With P[-2]=P[-1]=0:
# P_i = [raw_i=0] & !(P_(i-2) & !P_(i-1)).
# P_i is one on each triple start AND on the whole padding suffix.
# Idle(i) = P_i P_(i+1) for i<34 and P_34 for the last position.
CUTS=tuple(range(0,35,6))
def raw_test(s,w,p,i,erase=False):
    # z_(i-1) = P_(i-1) xor [raw_i=0] xor P_i. Expose that test
    # as the penultimate AND, before toggling P_i. Pay with three Z_IF.
    if not i or (i==1 and not erase):zero(s,w[i],p[i]);return
    c=s.new();b=p[i-1]
    if i>=2:
        a=p[i-2];s.x(b);s.ccx(a,b,c);s.x(b)
    s.x(c)
    def observe(q):
        s.pay(s.deferred.pop(('later_z',35-i)),[s.v[b]^s.v[p[i]]^s.v[q]])
    for q in w[i]:s.x(q)
    conjunction(s,w[i]+[c],p[i],observe if erase and i<=33 else None)
    for q in w[i]:s.x(q)
    s.x(c)
    if i>=2:
        s.x(b);s.pay(s.hmr([c]),[s.v[a]&s.v[b]]);s.x(b)
    else:s.release([c])

def fan_and(s,controls,dests):
    if not dests:return
    q=dests[0]
    for a in dests[1:]:s.cx(q,a)
    conjunction(s,controls,q)
    for a in dests[1:]:s.cx(q,a)
def count_inc(s,k,p,i,only=None):
    r=34-i
    ctrl=[p[i],p[i+1]] if i<34 else [p[34]]
    dest=[k[b][j] for b in CUTS if b<=r<=b+6 and (only is None or only==b)
          for j in bits((r-b)^(r-b+1))]
    fan_and(s,ctrl,dest)
def hand(s,old,new,d):
    # If old=7, the current zipped word is vacant when packing (and
    # contains exactly the three hidden bits when unpacking).
    c=s.new();conjunction(s,old,c)
    s.cswap(c,new,d[:3]);conjunction(s,old,c);s.release([c])
def zip_forward(s,w):
    s.stage='parse'
    p={};k={}
    for i in range(35):
        p[i]=s.new()
        raw_test(s,w,p,i)
        if i:
            r=35-i
            for b in CUTS:
                if b<=r<=b+6 and b not in k:k[b]=s.alloc(3)
            count_inc(s,k,p,i-1)
            if i-1<=32:s.cswap(p[i-1],w[i-1],w[i])
            if r in CUTS:
                c=s.new();s.ccx(p[i-1],p[i],c)
                s.cswap(c,k[r],w[i-1][:3]);s.release(k.pop(r))
                s.pay(s.hmr([c]),[s.v[p[i-1]]&s.v[p[i]]])
        if i>=2:s.deferred['p',i-2]=s.hmr([p.pop(i-2)])
    count_inc(s,k,p,34)
    for i,c in p.items():s.deferred['p',i]=s.hmr([c])
    assert len(k)==1
    return k[0]

def new_window(s,old,d,b):
    s.stage='window'
    new=s.alloc(3);hand(s,old,new,flat(d))
    s.deferred['old',b]=s.hmr(old)
    return new

def recover(s,f,g,b,cur,d):
    # b clocks performed. W=min(h,b) from the current common factors.
    # Previous window equals max(0,W-b+6) plus [h>b] in the low bit.
    # At b=35 use the last (five-clock) interval and no successor.
    s.stage='signatures'
    e=signature(s,f,g,b)
    lo=b-6 if b<35 else 30
    prev=s.alloc(3)
    # ANF on 0..b. A mask >b can never be contained in a valid input.
    coeff=[max(0,v-lo) for v in range(b+1)]
    for j in range(len(e)):
        for v in range(b+1):
            if v>>j&1:coeff[v]^=coeff[v^(1<<j)]
    for v in range(b+1):
        assert red(coeff[t] for t in range(v+1) if t&v==t)==max(0,v-lo)
        if coeff[v]:fan_and(s,[e[j] for j in bits(v)],[prev[t] for t in bits(coeff[v])])
    s.deferred['sig',b]=s.hmr(e)
    if cur is not None:
        greater(s,cur,0,prev[0])
        s.pay(s.deferred.pop(('old',b)),s.get(prev))
        hand(s,prev,cur,flat(d));s.release(cur)
    else:s.pay(s.deferred.pop('last'),s.get(prev))
    return prev

def zip_back(s,w,k0):
    s.stage='unzip'
    k={0:k0}
    for b in CUTS[1:]:
        k[b]=s.alloc(3);hand(s,k[b-6],k[b],w[34-b])
    # Pay each measured min(h,b) sign by its linear expansion in the
    # idle flags. Every summand is a Z_IF or CZ_IF on two live marks.
    cuts=CUTS[1:]+(35,)
    words={b:[0]*b.bit_length() for b in cuts}
    def bill(i):
        z=s.v[p[i]]
        if i<34:z&=s.v[p[i+1]]
        r=34-i
        for direction in (False,True):
            for side in (0,1):
                s.pay(s.deferred.pop(('idle',r,direction,side)),[z])
        for b in cuts:
            if r<b:
                for j in bits(r^(r+1)):words[b][j]^=z
    def idle(i,t):
        r=34-i;greater(s,k[6*(r//6)],r%6,t)
    p={}
    # A bounded checkpoint leaves two frontier marks live. The first
    # block is restored again only after erasing all later marks.
    border=11
    for i in range(35):
        p[i]=s.new()
        if i<=32:
            u=s.new();idle(i+1,u);s.x(u)
            ctrl=[u]
            if i:s.x(p[i-1]);ctrl.append(p[i-1])
            zero(s,w[i+1],p[i],ctrl)
            if i:s.x(p[i-1])
            s.x(u);idle(i+1,u);s.release([u])
        idle(i,p[i])
        s.pay(s.deferred.pop(('p',i)),[s.v[p[i]]])
        if i:bill(i-1)
        if i==34:bill(34)
        for b in list(k):
            if i==min(35-b,34):
                for j in range(max(0,28-b),35-b):count_inc(s,k,p,j,b)
                s.release(k.pop(b))
        if i==border:
            for j in reversed(range(border+1)):s.cswap(p[j],w[j],w[j+1])
            for j in reversed(range(border-1)):
                raw_test(s,w,p,j);s.release([p.pop(j)])
    assert not k
    for b in cuts:s.pay(s.deferred.pop(('sig',b)),words[b])
    for j in reversed(range(border+1,33)):s.cswap(p[j],w[j],w[j+1])
    for j in reversed(range(border+1,35)):
        raw_test(s,w,p,j,True);s.release([p.pop(j)])
    for j in range(border-1):
        p[j]=s.new();raw_test(s,w,p,j)
    for j in reversed(range(border+1)):
        raw_test(s,w,p,j,True);s.release([p.pop(j)])
    assert not p


# R29 arithmetic. For z=[q|F] and M=z*d, at an ordinary base point x
# multiply F(x) by d(x)+(1+1/q(x)) M(x). Thus only d needs a masked copy.
# On separations or idle clocks d=0; the pivot need not be a unit.
def quotient(s,f,g,d,z):
    n=len(g);assert len(f)==n+1
    s.stage='mask'
    if z is not None:
        m=s.alloc(24)
        for t,u in zip(m,flat(d)):s.ccx(z,u,t)
    s.stage='interpolate'
    p,_,rows=table(n)
    for i,row in enumerate(rows):
        a=s.get(f[0]);b=s.get(d[0])
        for j in range(1,len(f)):
            c=p[i][j] if j<n else power(i,j)
            if c:a=[x^y for x,y in zip(a,scale(s.get(f[j]),c))]
        if i:b=[x^y for x,y in zip(b,scale(s.get(d[1]),i))]
        if z is not None:
            c=s.get(m[:12])
            if i:c=[x^y for x,y in zip(c,scale(s.get(m[12:]),i))]
            coeff=1^int(INV[pm(i,i)^i^K])
            b=[x^y for x,y in zip(b,scale(c,coeff))]
        v=fields(a,b);s.charge(42)
        for w,c in zip(g,row):
            if c:s.add(w,scale(v,c))
    if z is not None:
        s.pay(s.hmr(m),[s.v[z]&s.v[u] for u in flat(d)])

def clock(s,f,g,d,debt):
    undo=debt is not None
    r=len(g);assert 1<=r<=34
    s.stage='is_shift'
    z=None
    if r>=2:
        split(s,f);z=s.new();zero(s,flat(f[:2]),z);split(s,f,True)
        if undo:s.pay(s.deferred.pop(('z',r)),[s.v[z]])
    if undo:split(s,d+g)
    else:quotient(s,f,g,d,z)
    def adjust():
        for (u,v),w in zip(adjustment(r),g):
            if u:s.add(w,scale(s.get(d[0]),u))
            if v:s.add(w,scale(s.get(d[1]),v))
    if undo:adjust()
    split(s,f)
    if z is not None:split(s,f[2:])
    def shear():
        s.stage='shear'
        # F0 += z F1 in q-adic coordinates. At r=2 F1 has only 12 bits.
        if z is not None:
            for a,b in zip(flat(f[:2]),flat(f[2:4])):s.ccx(z,b,a)
    shear()
    s.stage='remainder'
    if undo:
        divide(s,flat(f[:2]),flat(d))
        s.pay(debt,s.get(flat(d)))
    else:
        t=s.alloc(24);s.product(flat(f[:2]),flat(d),t)
        s.swap(t,flat(d));debt=s.hmr(t)
    shear()
    if z is not None:split(s,f[2:],True)
    split(s,f,True)
    if undo:quotient(s,f,g,d,z)
    else:adjust();split(s,d+g,True)
    s.stage='is_shift'
    if z is not None:
        if undo:
            s.deferred['later_z',r]=s.hmr([z])
        else:s.deferred['z',r]=s.hmr([z])
    return debt

def run_column(s,reg,win,old=None):
    if old is None:
        a=s.alloc(12);s.x(a[0])
        F,G=[a],[];book=[]
        for r in range(35):
            d=reg[68-2*r:70-2*r]
            book.append([F,G,d,None])
            F,G=d+G,F
    else:a,book,F,G=old
    for r in (range(35) if old is None else range(34,-1,-1)):
        f,g,d,debt=book[r];A=d+g
        if not old and r and r%6==0:win=new_window(s,win,d,r)
        assert s.live==855
        s.stage='stops'
        idle=s.new();greater(s,win,r%6,idle)
        add_idle(s,A if old else f,idle)
        # The idle facts are paid from the zipper marks after undo.
        s.deferred['idle',r,bool(old),0]=s.hmr([idle])
        if r:
            new=clock(s,f,g,d,debt)
            if old is None:book[r][3]=new
        s.stage='stops'
        idle=s.new();greater(s,win,r%6,idle)
        add_idle(s,f if old else A,idle)
        s.deferred['idle',r,bool(old),1]=s.hmr([idle])
        if old and r and r%6==0:win=recover(s,f,g,r,win,d)
        assert s.live==855
    if old is None:
        s.deferred['last']=s.hmr(win)
        return a,book,F,G
    s.x(a[0]);s.release(a)
    return win

def execute(t,output):
    s=Sim(t,880);before=s.v.copy()
    reg=[list(range(i,i+12)) for i in range(0,840,12)]
    w=[flat(reg[j:j+2]) for j in range(0,70,2)]
    win=zip_forward(s,w);assert s.live==843
    history=run_column(s,reg,win)
    F,G=history[-2:]
    assert s.live==852 and not any(s.v[i] for i in s.spare)
    frobenius(s,F+G,False)
    pending=s.open;mark=s.H;fwd=s.count.copy();peak=s.localpeak
    s.localpeak=s.live
    phase=s.probe(F+G,output)
    frobenius(s,F+G,True)
    win=recover(s,F,G,35,None,None)
    win=run_column(s,reg,win,history)
    assert s.live==843
    zip_back(s,w,win)
    assert s.live==840 and s.phase==phase and s.v==before
    assert s.pairs==s.H*len(t) and s.open==0 and not s.deferred
    back=s.count-fwd
    assert sum(fwd.values())+sum(back.values())==s.T
    assert fwd['interpolate']==back['interpolate']==42*595
    assert fwd['remainder']==99*34 and back['remainder']==372*34
    assert fwd['mask']==back['mask']==24*33
    assert fwd['shear']==back['shear']==2*(24*32+12)
    return dict(rows=len(t),forward=dict(fwd),reverse=dict(back),
        forward_T=sum(fwd.values()),return_T=sum(back.values()),total_T=s.T,
        peak_Q=s.peak,forward_Q=peak,return_Q=s.localpeak,midpoint_Q=852,
        hmr_forward=mark,hmr_return=s.H-mark,hmr_pending_at_probe=pending,
        sign_lane_pairs=s.pairs,phase_one=phase.bit_count(),input_sha=sha(t),
        output_sha=sha(output),failed_value=0,failed_return=0,failed_phase=0,unpaid=0)


def directed():
    rng=np.random.default_rng(763129);blocks=[]
    for m in range(36):
        for i in range(m-2):
            for d1 in (0,1,1<<12,0xdaaaed):
                a=np.zeros((35,2),np.int32)
                a[:m]=rng.integers(1,4096,(m,2),dtype=np.int32)
                a[i]=0;a[i+2]=[d1&4095,d1>>12]
                blocks.append(a)
        # For long overlapping runs of zeros every third digit is a unit.
        a=np.zeros((35,2),np.int32);a[:m,0]=1
        for i in range(0,m-2,3):a[i]=a[i+2]=0
        blocks.append(a)
    return np.concatenate([artificial(1),np.stack(blocks,axis=2)],axis=2)




def targeted_cases():
    # Offline only: synthesize original raw moments and verify against
    # the archived weighted failures. Re-run the R28 collision in the
    # squared-reversed orientation by undoing both linear transforms.
    rows=[];labels=[]
    for case in rec(28,'fresh')['cases']:
        x=np.array(case['roots'],np.int32)
        v=np.array(case['amplitudes'],np.int32)
        assert len(set(x.tolist()))==case['weight'] and x.all() and v.all()
        rows.append(moments(x[:,None],v[:,None]))
        labels.append(case['row'])
    assert labels==[652286,819153,932885]
    pair,desc=collision()
    assert desc['A']==[10,6]
    for i,case in enumerate(desc['examples']):
        z=sqrt[np.array(case['z'],np.int32)]
        x=INV[z];v=mul(sqrt[np.array(case['reversed_amplitudes'],np.int32)],
                      np.array([power(int(u),71) for u in z],np.int32))
        assert x.all() and v.all() and len(set(x.tolist()))==case['length']
        raw=moments(x[:,None],v[:,None])
        eq(sqtab[raw[0]],pair[i])
        case.update(original_points=x.tolist(),original_amplitudes=v.tolist())
        rows.append(raw)
    return np.vstack(rows).astype(np.uint16),labels,desc

def fixture():
    # Match the three independent R28 fingerprints: raw, conjugate
    # pair and jump_replay. Only physical input to execute() is the tape.
    arr=np.load(root(6)/'tmp'/'tape.npy',allow_pickle=False,mmap_mode='r')
    assert arr.shape==(103078,141) and arr.dtype==np.uint16
    extra,ids,desc=targeted_cases()
    a=directed()
    n=102400;N=n+len(extra)+a.shape[-1]
    T=np.empty((N,70),np.uint16);Y=np.empty((N,71),np.uint16)
    ref=rec(28,'conjugate')['physical'];jr=rec(28,'jump_replay')['check']
    agg={k:sha256() for k in ('raw','zip','pair','unrooted')}
    def digest(key,v):agg[key].update(np.ascontiguousarray(v,dtype='<u2'))
    def check_reference(t,y,z,offset,m):
        sl=slice(offset,offset+len(m))
        T[sl]=t.reshape(70,-1).T
        Y[sl]=oracle_pad(y,m).T
        if offset<=n:
            size=n-offset if offset<n else 3
            digest('zip',z.reshape(70,-1).T[:size])
            digest('unrooted',y.T[:size])
        if offset<n:digest('pair',sqrt[y].T)
    hist=Counter();fresh=[]
    for offset in range(0,n+1,1024):
        raw=arr[offset:offset+1024,:70] if offset<n else extra
        if offset<n:digest('raw',raw)
        t,H,m,events=extract(sqtab[raw[:,::-1].T])
        z,y,pos,end=oracle(t)
        eq(m,pos);assert end.max()<=2 and y[35].all() and (35-first(y[:36]!=0)==m).all()
        check_reference(t,y,z,offset,m)
        if offset<n:hist.update(events)
        else:
            assert events[3]==3
            for i,label in enumerate(ids):
                where=np.flatnonzero(end[:,i]==2)-2
                fresh.append(dict(row=label,weight=int(m[i]),zero_based_triple_starts=where.tolist(),
                    tape_sha=sha(T[n+i]),padded_sha=sha(Y[n+i])))
            # R13 placed.extraction writes i+1 in the first_nonunit report.
            assert [r['zero_based_triple_starts'] for r in fresh]==[[20],[5],[]],fresh
            eq(z[:,:,3],z[:,:,4]);assert not np.array_equal(Y[n+3],Y[n+4])
            assert m[3:].tolist()==[2,4] and not np.array_equal(T[n+3],T[n+4])
            desc.update(padded_sha=[sha(Y[n+3]),sha(Y[n+4])])

    assert set(hist)=={1}
    hashes={k:v.hexdigest() for k,v in agg.items()}
    hashes.update(tape=sha(T[:n]),padded=sha(Y[:n]),with_three=sha(T[:n+3]))
    assert hashes==dict(raw=ref['raw_sha'],pair=ref['pair_sha'],tape=ref['source_sha'],
        padded=ref['padded_sha'],zip=jr['zipped_sha'],unrooted=jr['output_sha'],with_three=jr['input_sha']),hashes
    print('MATCH R28',hashes,flush=True)
    z,y,m,h=oracle(a);check_reference(a,y,z,n+5,m)
    assert set(m)==set(range(36)) and set(np.flatnonzero((h==2).any(1)))==set(range(2,35))
    report=dict(weighted_rows=n,weighted_simple_steps=hist[1],weighted_triples=0,
        fresh=fresh,collision=desc,structural=dict(rows=len(m),idle_lengths=36,
        consecutive_triples=int(((h[3:]==2)&(h[:-3]==2)).any(0).sum()),
        triple_starts=33,triples=int((h==2).sum()),zero_high=int(((h==2)&(~a.any(1))).sum())),
        matched_R28=hashes,weighted_file='free_width_arch_06/tmp/tape.npy [0:102400,0:70]')
    return T,Y,report


def main():
    for k in (3,6,12,24):tensor(k)
    assert negative()
    t,out,data=fixture()
    measurement=execute(t,out)
    assert measurement['peak_Q']==880 and measurement['total_T']<=80000
    print('GATE',measurement,flush=True)
    prev=rec(28,'jump_replay')['check']
    simple=rec(28,'conjugate')['physical']['ledger']
    baseline=simple['column']+simple['undo_column']
    cost=measurement['total_T']
    assert baseline==68680 and prev['total_T']==111380
    scope=('Only the supplied natural 35-digit R13 tape of the squared reversed '
           'moments, with jump lengths 1 and 3. Output is the R28 conjugate '
           'squarefree (H_h D,H_h A_2464) at 852 live qubits. Phase probe, then undo.')
    comparison=dict(R28_jump_replay_T=prev['total_T'],R28_jump_replay_Q=prev['peak_Q'],
        R28_simple_T=baseline,over_simple_T=cost-baseline,
        below_R28_jump_replay_T=prev['total_T']-cost,
        caveat='R28 jump replay stops before squarefree padding. R28 simple omits triple jumps.')
    verified=dict(scope=scope,physical=measurement,cohorts=data,comparison=comparison,
        coding='p_i marks the start of 0 N any and every idle digit. Window c_B=clip(h-B,0,7) at B=0,6,...,30.',
        implementation='Bit planes for nonlinear gates. Scratch-free linear changes composed. Independent collapsed-block oracle. Every HMR sign checked per lane.',
        width='840 input + 12 seed + 3 bits of c_B + 1 q-zero flag + 24 shared mask, product or divider wires. Scratch at all other steps charged separately.',
        family=family(),modulus='0x1053',q=2048,after_root=2464,
        tensor_basis_pairs=sum(k*k for k in (3,6,12,24)),
        tensor_ranks={str(k):len(tensor(k)) for k in (3,6,12,24)},negative_HMR_caught=True,
        script_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    projected=dict(build=False,net_saving=None,new_score=None,full_Q=None,full_T=None,
        official_run=False,upload=False,
        missing=['Physical extraction of the natural tape and inverse',
                 'Jumps of length at least five and pivot exceptions downstream',
                 'Connected converter, scan and end-to-end resource accounting'])
    handoff=dict(**projected,scope=scope,profile=measurement,comparison=comparison,
        interface='No input flags. Original R13 order. Output after coefficientwise root. No spare live quantum tags at phase.',
        arithmetic='For z=[q divides F], form M=z*d once. Use d(x)+(1+1/q(x))*M(x) with F(x), and F0+z F1 at the q residue.',
        restoration='Pair signatures at six-clock cuts. Reverse z measured and paid by two parser marks and the existing raw zero test.',
        weighted_rows=data['weighted_rows'],fresh=data['fresh'],collision=data['collision'],
        structural=data['structural'],script_sha256=verified['script_sha256'])
    for name,obj in [('receipt.json',dict(VERIFIED=verified,PROJECTED=projected)),('handoff.json',handoff)]:
        path=HERE/name
        path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        assert json.loads(path.read_text(encoding='utf-8'))==json.loads(json.dumps(obj))
        print(name,sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()

