# SPDX-License-Identifier: Apache-2.0
r"""Fixed DQI [4095,4025,71], q-adic first column. CPU only.
Standalone implementation. R06 rows and R13, R25, R27 JSON data read only.
No prior module is imported. Run python -I -B ..\guard.py check.py.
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
    z=zeros(len(a)+len(b)-1,b.shape[-1])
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
def specials():
    out=[]
    for m in range(1,36):
        roots=np.arange(1,m+1,dtype=np.int32)
        indices=[k for e in range((m+1)//2) for k in (35-e,36-m+e)]
        amps=zeros(m,len(indices))
        for i,x in enumerate(roots.tolist()):
            b=x
            for y in roots.tolist():
                if x!=y:b=pm(b,x^y)
            amps[i]=[INV[pm(b,power(pm(x,x)^x^K,k))] for k in indices]
        out.append(moments(roots[:,None],amps))
    return np.vstack(out)
def held(i,name):
    out=[]
    for case in rec(i,name)['examples']:
        x=np.array(case['roots'],np.int32)
        v=np.array(case.get('amplitudes',range(1,len(x)+1)),np.int32)
        out.append(moments(x[:,None],v[:,None]))
    return np.vstack(out)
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

def samples():
    mat=np.load(root(6)/'tmp'/'tape.npy',allow_pickle=False,mmap_mode='r')
    assert mat.shape==(103078,141) and mat.dtype==np.uint16
    yield 'weighted',mat[:102400,:70]
    yield 'historical',mat[102400:102414,:70]
    yield 'directed',mat[102414:,:70]
    yield 'missed_draws',held(13,'distribution')
    yield 'synthetic',specials()
    yield 'extra',held(25,'further')
    yield 'zero',zeros(1,70)
    yield 'terminal_collision',collision()[0]
    # Construct original inputs whose R27 reversal is the desired stress case.
    yield 'reversed_stress',np.vstack((specials(),held(13,'distribution'),mat[102414:,:70]))[:,::-1]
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


def fixture(full):
    info={};Ts=[];Zs=[];Ys=[];bound=[]
    reference=rec(27,'product')['cohorts'];q=qpow35()
    for name,rows in samples():
        rawhash=sha(rows);revhash=sha(rows[:,::-1])
        if name in reference:
            assert rawhash==reference[name]['hashes']['original'],name
            assert revhash==reference[name]['hashes']['reverse']
        if not full and name=='weighted':rows=rows[::511]
        hist=Counter();dp=sha256();da=sha256();tm=sha256();nerr=0
        for start in range(0,len(rows),2048):
            raw=rows[start:start+2048,::-1].T.astype(np.int32)
            t,H,pos,events=extract(raw)
            z,y,m,h=oracle(t);eq(m,pos);hist.update(events)
            assert y[35].all() and (35-first(y[:36]!=0)==m).all()
            r=prod(H,y[:36]);r[:35]^=y[36:]
            for i in range(34,-1,-1):
                r[i:i+70]^=mul(q[:70,None],r[70+i])
            assert not r[:70].any()
            dp.update(np.ascontiguousarray(np.vstack((y[:36],r[70:])).T,dtype='<u2'))
            a=t.reshape(70,-1).T.astype('<u2');b=y.T.astype('<u2')
            tm.update(a.tobytes());da.update(b.tobytes())
            Ts.append(a);Zs.append(z.reshape(70,-1).T.astype('<u2'));Ys.append(b)
            u=h.max(0);bound.append(u)
            nerr+=int((u>1).sum())
        if name in reference and (name!='weighted' or full):
            assert dp.hexdigest()==reference[name]['hashes']['DP'],name
        info[name]=dict(rows=len(rows),original_sha=rawhash,reverse_sha=revhash,
            DP_sha=dp.hexdigest(),DA_sha=da.hexdigest(),tape_sha=tm.hexdigest(),
            rows_with_jumps=nerr,histogram=dict(sorted(hist.items())))
        print(name,len(rows),nerr,dict(hist),flush=True)
    return (np.vstack(Ts),np.vstack(Zs),np.vstack(Ys),np.concatenate(bound)),info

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

def conjunction(s,a,t):
    # Bounded-scratch split (R24/neon_compat). Each internal AND erases
    # immediately with an HMR controlled-Z correction on the same pair.
    n=len(a)
    if n==1:s.cx(a[0],t);return
    if n==2:s.ccx(a[0],a[1],t);return
    f=len(s.spare)
    if n-2>f:
        assert f>=1,(n,f)
        k=partition(n,f)[1]
        q=s.new();conjunction(s,a[:k],q)
        conjunction(s,[q]+a[k:],t)
        conjunction(s,a[:k],q);s.release([q]);return
    st=[];p=a[0]
    for x in a[1:-1]:
        v=s.new();s.ccx(p,x,v);st.append((p,x,v));p=v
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
def empty_prefix(s,a,t,neg=()):
    for q in neg:s.x(q)
    zero(s,a,t,neg)
    for q in neg:s.x(q)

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

def raw_marks(s,w,m,limit,undo):
    # The guards use only previous marks. An interior location is covered by
    # either its previous or its penultimate mark. Active blocks have a nonzero
    # central digit. A fully empty window is padding, not another jump.
    for i in (reversed(range(35)) if undo else range(35)):
        k=min(limit,(34-i)//2)
        if not k:continue
        end=min(33,i+2*k-1) if k else 33
        if not undo and end>len(m):m.extend(s.alloc(end-len(m)))
        prev=m[max(0,i-2):i];start=s.new()
        if prev:empty_prefix(s,[],start,prev)
        else:s.x(start)
        tail=s.new()
        def create(j):
            c=[start]+([m[i+2*j-2]] if j else [])
            zero(s,w[i+j],m[i+2*j],c)
        def last():
            zero(s,w[i+k],tail,[start]+([m[i+2*k-2]] if k else []))
        def remove():
            if k:s.x(m[i])
            zero(s,w[i],tail,[start]+([m[i]] if k else []))
            if k:s.x(m[i])
        if not undo:
            for j in range(k):create(j)
            last()
        else:remove()
        for j in range(k):s.cx(tail,m[i+2*j])

        if undo:
            last()
            for j in reversed(range(k)):create(j)
        else:remove()
        s.release([tail])
        if prev:empty_prefix(s,[],start,prev)
        else:s.x(start)
        s.release([start])
        if undo:
            prev_k=limit
            prior=min(33,i+2*prev_k-2) if i else 0
            s.release(m[prior:]);del m[prior:]
def zip_marks(s,w,m,h,undo):
    # After processing i..34, h stores min(real padding, 35-i).
    # In forward order one new bit suffices when 35-i is a power of two.
    # An active zero is always a marker or a payload preceded by a marker.
    for i in (range(35) if undo else reversed(range(35))):
        n=35-i;grow=not(n&(n-1));inside=1<=i<=33
        if not undo and grow:h.append(s.new())
        if undo and inside:m.append(s.new())
        assert len(h)==n.bit_length() and len(m)==min(33,i)
        def advance():
            inc=bits(n^(n-1))
            for j in inc[1:]:s.cx(h[0],h[j])
            empty_prefix(s,w[i],h[0],m[max(0,i-2):i])
            for j in inc[1:]:s.cx(h[0],h[j])
        if undo:
            if inside:
                # A zero at i is a separator iff i-1 was not a separator
                # and i+1 is active. The last active payload may be zero.
                prev=m[max(0,i-2):i-1]
                if n==2:empty_prefix(s,w[i],m[i-1],h+prev)
                else:
                    cold=s.new();greater(s,h,n-2,cold)
                    empty_prefix(s,w[i],m[i-1],[cold]+prev)
                    greater(s,h,n-2,cold);s.release([cold])
                s.pay(s.deferred.pop(('marker',i)),[s.v[m[i-1]]])
            advance()
            if grow:s.release([h.pop()])
        else:
            advance()
            if inside:s.deferred['marker',i]=s.hmr([m.pop()])
def route(s,w,m,limit,undo):
    # The j-th digit of a block moves e-j places. Shorter swaps before
    # this swap exchange two zeros. There are no overlaps between blocks.
    for i in (reversed(range(33)) if undo else range(33)):
        k=min(limit,(34-i)//2)
        for j in (reversed(range(1,k+1)) if undo else range(1,k+1)):
            a=m[i:i+2*j:2];assert len(a)==j
            if j==1:s.cswap(a[0],w[i],w[i+j]);continue
            c=s.new();conjunction(s,a,c);s.cswap(c,w[i],w[i+j])
            if j==2:s.pay(s.hmr([c]),[s.v[a[0]]&s.v[a[1]]])
            else:conjunction(s,a,c);s.release([c])
def convert(s,reg,h,limit,undo):
    w=[flat(reg[i:i+2]) for i in range(0,70,2)]
    m=[]
    if undo:zip_marks(s,w,m,h,True)
    else:raw_marks(s,w,m,limit,False)
    route(s,w,m,limit,undo)
    if undo:raw_marks(s,w,m,limit,True)
    else:zip_marks(s,w,m,h,False)
    assert not m

# R13 first_column.py: interpolation in the ordinary X basis. Rebuild the
# quotient from r points after removing the remainder. Linear gates implemented
# below have no scratch. In particular evaluation uses the constant term as
# pivot. Fanout to a column uses one nonzero entry as reversible target.
def split(s,b,back=False):
    for i in (range(2,len(b)) if back else range(len(b)-1,1,-1)):
        z=s.get(b[i]);s.add(b[i-1],z);s.add(b[i-2],scale(z,K))
def grid(s,b,back=False):
    for j in (reversed(range(0,len(b)-2,2)) if back else range(0,len(b)-2,2)):
        split(s,b[j:],back)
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
def accumulate(s,f,d,z,ret):
    n=len(z);p,plain,quot=table(n);rows=quot if ret else plain
    for i,row in enumerate(rows):
        # z += interpolation column * f(i) * d(i). All inputs disjoint.
        a=s.get(f[0]);b=s.get(d[0])
        for j in range(1,len(f)):
            c=p[i][j] if j<n else power(i,j)
            if c:a=[x^y for x,y in zip(a,scale(s.get(f[j]),c))]
        if i:b=[x^y for x,y in zip(b,scale(s.get(d[1]),i))]
        v=fields(a,b);s.charge(42)
        for w,c in zip(z,row):
            if c:s.add(w,scale(v,c))
@cache
def adjustment(n):
    a=table(n)[2]
    return [(red(row),red(pm(k,v) for k,v in enumerate(row))) for row in zip(*a)]
def pocket(s,data,slot,back=False,key=None):
    # Controlled exchange of a flag register with a word known zero on
    # precisely the branch that needs storage. One CCX per stored bit.
    if not back:
        c=s.new();zero(s,data,c);s.x(c)
        for t,w in zip(data,slot):
            s.cx(t,w);s.ccx(c,w,t)
        s.release(data)
        return c
    assert set(data)<=s.spare
    s.spare.difference_update(data)
    for t,w in zip(data,slot):
        s.ccx(key,w,t);s.cx(t,w)
    s.x(key);zero(s,data,key);s.release([key])

def arithmetic(s,f,g,d,h,marks,following,debt):
    before=s.T;r=len(g);assert r and len(f)==r+1
    s.stage='arithmetic'
    if debt is None:accumulate(s,f,d,g,True)
    else:split(s,d+g)
    def adjust():
        for (x,y),w in zip(adjustment(r),g):
            if x:s.add(w,scale(s.get(d[0]),x))
            if y:s.add(w,scale(s.get(d[1]),y))
    if debt is not None:adjust()
    split(s,f)
    # First two words now hold R mod q. Store R(0) instead of quotient[0]
    # when available. It vanishes on the h>0 branch. For r=1 use d_next,
    # guaranteed zero whenever h>=4. Shifted R has a vacant top word.
    s.stage='parking'
    if r>=2:
        s.set(f[2],scale(s.get(f[2]),K));s.add(f[2],s.get(f[0]))
        labels,slot=h,f[2]
    else:labels,slot=h[2:],following[0]
    c=pocket(s,labels,slot)
    shift=[bit for _,bit in marks]
    if len(shift)>2:
        assert r>=8
        u=pocket(s,shift,f[-1])
    s.stage='arithmetic'
    if debt is None:
        z=s.alloc(24);s.product(flat(f[:2]),flat(d),z)
        s.swap(z,flat(d));m=s.hmr(z)
    else:
        divide(s,flat(f[:2]),flat(d))
        s.pay(debt,s.get(flat(d)));m=None
    s.stage='parking'
    if len(shift)>2:pocket(s,shift,f[-1],True,u)
    pocket(s,labels,slot,True,c)
    if r>=2:
        s.add(f[2],s.get(f[0]));s.set(f[2],scale(s.get(f[2]),int(INV[K])))
    split(s,f,True)
    s.stage='arithmetic'
    if debt is None:
        adjust();split(s,d+g,True)
    else:accumulate(s,f,d,g,True)
    return m

def normalize(s,f,limit,undo):
    # q-adic barrel, no additional word. On a shift by j pairs, all j
    # leading pairs are known zero, hence n-2j controlled word swaps.
    grid(s,f);marks=[];n=len(f)
    for k in reversed(range(min(limit,(n-1)//2).bit_length())):
        j=2<<k;c=s.new()
        zero(s,flat(f[:j]),c)
        if undo:s.pay(s.deferred.pop(('shift',n,j)),[s.v[c]])
        for i in range(n-j):s.cswap(c,f[i],f[i+j])
        marks.append((j,c))
    return marks
def unnormalize(s,f,marks,undo):
    for j,c in reversed(marks):
        for i in reversed(range(len(f)-j)):s.cswap(c,f[i],f[i+j])
        if undo:
            zero(s,flat(f[:j]),c);s.release([c])
        else:s.deferred['shift',len(f),j]=s.hmr([c])
    grid(s,f,True)

def remove_h(s,D,h):
    # D*=X^h D with D(0)!=0. XOR the binary differences as prefixes
    # become available. Outer seven-word groups keep one boundary each.
    def block(i,c,undo):
        chain=[];left=[c] if c is not None else []
        for j in range(i,i+7):
            if undo and j==i+6:z=ends.pop()
            else:z=s.new()
            zero(s,D[j],z,left)
            if not undo:
                for a in bits((j+1)^j):s.cx(z,h[a])
            if j<i+6:
                chain.append((left,j,z));left=[z]
            elif undo:s.release([z])
            else:ends.append(z)
        for ctrl,j,z in reversed(chain):
            zero(s,D[j],z,ctrl);s.release([z])
    ends=[]
    for i in range(0,35,7):block(i,ends[-1] if ends else None,False)
    for i in reversed(range(0,35,7)):block(i,ends[-2] if i else None,True)
    assert not ends

def synthesis(s,reg,h,limit,undo,history=None):
    if not undo:
        a=s.alloc(12);s.x(a[0]);F=[a];G=[];book=[]
        for i in range(35):
            d=reg[68-2*i:70-2*i];book.append([F,G,d,None])
            F,G=d+G,F
    else:
        a,book,F,G=history
    for i in (reversed(range(35)) if undo else range(35)):
        f,g,d,debt=book[i];A=d+g
        s.stage='stop';idle=s.new();greater(s,h,i,idle)
        if undo:s.pay(s.deferred.pop(('idle',i)),[s.v[idle]])
        s.cx(idle,(A if undo else f)[-1][0])
        if i:
            s.stage='normalize';marks=normalize(s,f,limit,undo);grid(s,f,True)
            new=arithmetic(s,f,g,d,h,marks,reg[66-2*i:68-2*i],debt)
            if not undo:book[i][3]=new
            s.stage='normalize';grid(s,f);unnormalize(s,f,marks,undo)
        # Clock zero uses wiring only: d*1 or d=0 on the idle lane.
        s.stage='stop';s.cx(idle,(f if undo else A)[-1][0])
        if undo:
            greater(s,h,i,idle);s.release([idle])
        else:s.deferred['idle',i]=s.hmr([idle])
    if not undo:return a,book,F,G
    s.x(a[0]);s.release(a)

def execute(t,zip_t,out,limit):
    cap=880
    s=Sim(t,cap);before=s.v.copy();reg=[list(range(i,i+12)) for i in range(0,840,12)]
    h=[]
    s.stage='recode'
    convert(s,reg,h,limit,False)
    assert s.v[:840]==pack(zip_t),'recoding'
    assert len(h)==6 and s.live==846 and s.open==33
    peak_code=s.localpeak;s.localpeak=s.live
    s.stage='stop';history=synthesis(s,reg,h,limit,False)
    f,g=history[-2:]
    assert s.open==816+len(s.deferred)
    dh=s.hmr(h);pending=s.open
    assert s.live==852 and not any(s.v[i] for i in s.spare)
    peak_kernel=s.localpeak;Fwd=s.count.copy();mark=s.H;s.localpeak=s.live
    p=s.probe(f+g,out)
    h=s.alloc(6);s.stage='clear_length';remove_h(s,f,h);s.pay(dh,s.get(h))
    synthesis(s,reg,h,limit,True,history)
    assert s.open==33 and s.v[:840]==pack(zip_t)
    peak_kernel=max(peak_kernel,s.localpeak);s.localpeak=s.live
    s.stage='recode';convert(s,reg,h,limit,True);assert not h
    peak_code=max(peak_code,s.localpeak)
    assert s.live==840 and s.phase==p and s.v==before
    assert s.pairs==s.H*len(t) and s.open==0 and not s.deferred
    back=s.count-Fwd
    assert sum(Fwd.values())+sum(back.values())==s.T
    assert Fwd['arithmetic']==28356 and back['arithmetic']==37638
    assert s.H>mark
    return dict(rows=len(t),forward=dict(Fwd),reverse=dict(back),
        forward_T=sum(Fwd.values()),return_T=sum(back.values()),total_T=s.T,
        recode_total_T=s.count['recode'],kernel_total_T=s.T-s.count['recode'],
        peak_Q=s.peak,recode_peak_Q=peak_code,kernel_peak_Q=peak_kernel,midpoint_Q=852,
        hmr_forward=mark,hmr_return=s.H-mark,hmr_pending_at_probe=pending,
        sign_lane_pairs=s.pairs,phase_one=p.bit_count(),input_sha=sha(t),zipped_sha=sha(zip_t),
        output_sha=sha(out),failed_value=0,failed_return=0,failed_phase=0,unpaid=0)

def test(limit,fixture,info):
    a=artificial(limit)
    # Include explicitly ambiguous tapes. d_e=0 on the first synthesis block
    # collides after interleaving with shorter support. h must disambiguate.
    if limit:
        for i in range(1,limit+1):
            j=2*i+1
            if j<35:
                a[:,:,i]=0;a[0,:,i]=1;a[i+1,0,i]=3
    z,y,m,h=oracle(a)
    k=first(y[:36]!=0)==35-m
    art=a[:,:,k].reshape(70,-1).T.astype('<u2')
    zipa=z[:,:,k].reshape(70,-1).T.astype('<u2')
    outa=y[:,k].T.astype('<u2')
    selected=fixture[-1]<=limit+1
    counts={};pos=0
    for name,r in info.items():
        stop=pos+r['rows'];num=int(selected[pos:stop].sum())
        counts[name]=dict(admitted=num,excluded=stop-pos-num);pos=stop
    cases=[np.vstack((x[selected],b)) for x,b in zip(fixture,(art,zipa,outa))]
    T,Z,Y=cases
    size=35-first(Y[:,:36].T!=0)
    idx=np.flatnonzero(size>0)
    at=Z.reshape(len(T),35,2)[idx,size[idx]-1]
    leading_blank=int((~at.any(1)).sum())
    assert leading_blank>0
    r=execute(*cases,limit)
    r.update(cohorts=counts,structural=len(art),structural_filtered=int((~k).sum()),
            fully_zero_last_digit=leading_blank,zero_X_last_digit=int((at[:,1]==0).sum()))
    print('GATE',limit,r['rows'],r['peak_Q'],r['forward'],r['reverse'],r['total_T'],r['sign_lane_pairs'],flush=True)
    return r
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

def main():
    for k in (3,6,12,24):tensor(k)
    f,info=fixture(True)
    assert sum(info[k]['rows'] for k in rec(27,'product')['cohorts'])==103737
    assert info['weighted']['rows']==102400
    assert info['directed']['rows']==664
    assert info['terminal_collision']['histogram']=={1:3,3:1}
    sub={}
    for e in (1,3,17):
        r=test(e,f,info);sub[str(2*e+1)]=r
        assert r['peak_Q']<=880 and r['cohorts']['weighted']['admitted']==102400
        if e>=3:assert all(not r['cohorts'][k]['excluded'] for k in rec(27,'product')['cohorts'])
        if e==17:assert all(not v['excluded'] for v in r['cohorts'].values())
    assert set(info['reversed_stress']['histogram'])==set(range(1,36,2))
    verified=dict(scope='R13 35 q digits to X^h D,X^h A and back. Fixed DQI only. R27 orientation. Exact bit planes for all nonlinear gates, composed scratch-free linear maps, symbolic HMR, probe phase only.',
        fields=dict(modulus='0x1053',q='X^2+X+2048',rank={str(n):len(tensor(n)) for n in (3,6,12,24)},tensor_basis_tests=sum(n*n for n in (3,6,12,24))),
        r27_rows=103737,cohorts=info,coherent=sub,collision=collision()[1],negative_HMR_caught=negative(),
        input_contract='Only 840 bits of R13 tape. No auxiliary decisions. A zero high digit is allowed. Constant term of the true unpadded locator is nonzero.',
        structural_contract='Synthetic tapes are separate from physical support incidence. Filter requires ord_X D*=35-m. The sampled bounds 3 and 7 restrict jumps by design. No postselection inside any circuit.',
        evidence='DP from polynomial long division of H*D*+A* by q^35, bitwise SHA against R27. H, tape and reference D*,A* prepared offline.',
        tape_file='free_width_arch_06/tmp/tape.npy',script_sha=sha256(Path(__file__).read_bytes()).hexdigest())
    # Archived R24 readout below is at 889 Q. The comparison at 880 Q is
    # only a target for a future compatible adapter, without independence claims.
    estimate={key:dict(tape_plus_R24_static_T=r['total_T']+140553,
        remaining_if_readout_140000_at_880=308939-140000-r['total_T'])
        for key,r in sub.items()}
    projected=dict(build=False,net_saving=None,new_score=None,full_Q=None,full_T=None,
        official_run=False,upload=False,
        scenarios=estimate,adaptor='R24 neon_compat 140553 static T including S3/Chien, 889 Q, masks need R27 orientation. 140000 T at 880 Q is hypothetical.',
        missing=['reversible extraction of R13 tape from reversed raw moments and its inverse',
                 'attachment to R27-oriented adapter, S3 and Chien including singular pivots',
                 'global programming, resource accounting and independent qualification'])
    handoff=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
        scope=verified['scope'],algorithm='Zipper d_e,0,d_(e-1),...,0,d_0 with q valuation shift only on multiplicand; coherent h computed after routing and recovered from D*.',
        profiles={k:{q:r[q] for q in ('rows','forward_T','return_T','total_T','kernel_total_T','recode_total_T','peak_Q','midpoint_Q','hmr_pending_at_probe','sign_lane_pairs','output_sha','cohorts')} for k,r in sub.items()},
        claims='Profile 35 handles every odd jump. Profiles 3 and 7 are separate restricted circuits, not dynamically selected.',
        collision=verified['collision'],scenarios=estimate,missing=projected['missing'])
    for filename,obj in [('receipt.json',dict(VERIFIED=verified,PROJECTED=projected)),('handoff.json',handoff)]:
        path=HERE/filename
        path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        assert json.loads(path.read_text(encoding='utf-8'))==json.loads(json.dumps(obj))
        print(filename,sha256(path.read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
