# SPDX-License-Identifier: Apache-2.0
"""Bit-sliced reversible gates. Arithmetic on integer labels is only for
public circuit synthesis, linear maps and independent test construction."""
from collections import Counter
from contextlib import contextmanager, ExitStack
from functools import lru_cache
import hashlib, struct

BASIS = (1,937,1198,70,196,1441,12,959,1853,808,1328,2937)
def lowbits(n):
    while n:
        b=n&-n
        yield b.bit_length()-1
        n ^= b

def acc(it):
    v=0
    for b in it:v^=b
    return v

def original(x,y):
    r=0
    while y:
        if y&1:r^=x
        x<<=1
        if x&4096:x^=0x1053
        y>>=1
    return r
elem=[acc(BASIS[i] for i in lowbits(v)) for v in range(4096)]
coord={x:i for i,x in enumerate(elem)}
assert len(coord)==4096
def mul(x,y):
    return coord[original(elem[x],elem[y])]
def pw(x,k):
    r=1
    while k:
        if k&1:r=mul(r,x)
        x=mul(x,x); k>>=1
    return r
def sq(x):return mul(x,x)
def inv(x):return pw(x,62)

C=sq(8)^8
assert 0<C<8 and pw(8,8)==9 and all(pw(i,8)==i for i in range(8))
def bits(n):return [1<<i for i in range(n)]
def forms(n,fn):return tuple(fn(b) for b in bits(n))
def apply(cols,x):return acc(cols[i] for i in lowbits(x))

def right_inverse(cols,n):
    # Right inverse on the image of the given linear transformation.
    piv={}
    for i,x in enumerate(cols):
        w=1<<i
        while x:
            t=x.bit_length()-1
            if t not in piv:
                piv[t]=(x,w);break
            y,z=piv[t];x^=y;w^=z
    ret=[]
    for x in bits(n):
        w=0
        for t,(y,z) in sorted(piv.items(),reverse=True):
            if (x>>t)&1:
                x^=y;w^=z
        ret.append(w)
    return tuple(ret)
AS=right_inverse(forms(6,lambda x:sq(x)^x),6)
assert all((apply(AS,sq(x)^x)==x^(x&1)) for x in range(64))
# Form products with one CCX per rank-one summand. F64 = F8[beta], beta^2=beta+C.
def tensor3():
    z=[sq(1<<i) for i in range(3)]
    for i in range(3):
        for j in range(i):
            w=mul(1<<i,1<<j)
            z[i]^=w;z[j]^=w
            yield (1<<i)|(1<<j),(1<<i)|(1<<j),w
    for i,w in enumerate(z):yield 1<<i,1<<i,w
T3=tuple(tensor3())
# F64 over F4, variant of the five-point m6 identity from R2 chair/retain.py.
ETA=next(t for t in range(2,64) if pw(t,9)==1 and pw(t,3)!=1)
OM=pw(ETA,3)
assert sq(OM)==OM^1
TO4=right_inverse((1,OM),6)
assert [apply(TO4,v) for v in (0,1,OM,OM^1)]==[0,1,2,3]
B4=(1,2,4)
TO64=tuple(mul(i,j) for i in B4 for j in (1,OM))
FROM64=right_inverse(TO64,6)
assert all(apply(TO64,apply(FROM64,i))==i for i in range(64))
def components(x):
    y=apply(FROM64,x)
    return [apply((1,OM),(y>>(2*i))&3) for i in range(3)]
def adj(cols,m):
    return sum(((v&m).bit_count()&1)<<i for i,v in enumerate(cols))
# Rank-three multiplication in F4. Coefficients in the last column are F64 elements.
T2=((1,1,OM^1),(2,2,1),(3,3,OM))
def t4(x,y,scale):
    for a,b,w in T2:yield adj(x,a),adj(y,b),mul(scale,w)
def tensor6():
    # Evaluate degree-two polynomials at four finite points and infinity.
    points=(0,1,OM,OM^1)
    for t in (*points,None):
        def ev(x):
            p,q,r=components(x)
            val=r if t is None else p^mul(t,q^mul(t,r))
            return apply(TO4,val)
        # L_t(X)=(X^4+X)/(X+t) because the derivative is 1. L_inf=X^4+X.
        coeff=1
        for y in points:
            if y!=t:coeff=mul(coeff,y^2)
        yield from t4(forms(6,ev),forms(6,ev),coeff)
T6=tuple(tensor6())
assert len(T6)==15
for t,n in ((T3,3),(T6,6)):
    for i in bits(n):
        for j in bits(n):
            assert acc(w for a,b,w in t if i&a and j&b)==mul(i,j)
assert all(mul(i,1<<(j+6))==mul(i,1<<j)<<6 for j in range(6) for i in range(64))

# Encoding of a quadratic function into independent phase terms (wire tuple, output mask).
def lin(w,cols):
    assert len(w)==len(cols)
    return [((x,),m) for x,m in zip(w,cols) if m]
def bill(x,y,fn):
    return [((u,v),fn(1<<i,1<<j)) for i,u in enumerate(x)
            for j,v in enumerate(y) if fn(1<<i,1<<j)]
def gate(c,w,cols=None):
    if cols is None:cols=bits(len(w))
    return [((c,z),t) for z,t in zip(w,cols,strict=True) if t]
def qform(w,fn):
    assert fn(0)==0
    out=lin(w,forms(len(w),fn))
    for j,y in enumerate(w):
        for i,x in enumerate(w[:j]):
            m=fn((1<<i)+(1<<j))^fn(1<<i)^fn(1<<j)
            if m:out.append(((x,y),m))
    return out

class Machine:
    names=('X','CX','CCX','CSWAP','SWAP','HMR','Z_IF','CZ_IF')
    def __init__(self,w,n):
        assert len(w)==840
        self.v=list(w)+[0]*36
        self.ones=(1<<n)-1
        self.n=n
        self.X=[list(range(12*i,12*i+12)) for i in range(35)]
        self.D=[w[:6] for w in self.X]
        self.G=[list(range(420+12*i,432+12*i)) for i in range(35)]
        self.free=list(range(875,839,-1))
        self.occupied=[True]*840+[False]*36
        self.peak=840
        self.op=Counter()
        self.sha=hashlib.sha256()
        self.segment=Counter()
        self.label='boundary'
        self.pending=None
        self.signs=0
    def log(self,kind,i,j=65535,k=65535):
        self.op[self.names[kind]]+=1
        self.sha.update(struct.pack('<BHHH',kind,i,j,k))
        if kind in (2,3):self.segment[self.label]+=1
    def get(self,n):
        assert n<=len(self.free),(self.label,n,len(self.free))
        r=[]
        for _ in range(n):
            i=self.free.pop()
            assert self.v[i]==0 and not self.occupied[i]
            self.occupied[i]=True
            r.append(i)
        self.peak=max(self.peak,876-len(self.free))
        return r
    def drop(self,w):
        for i in w:
            assert i>=840 and self.occupied[i] and self.v[i]==0,(self.label,i,self.v[i].bit_count())
            self.occupied[i]=False
            self.free.append(i)
    def x(self,i):
        assert self.occupied[i]
        self.v[i]^=self.ones;self.log(0,i)
    def cx(self,i,j):
        assert i!=j and self.occupied[i] and self.occupied[j]
        self.v[j]^=self.v[i];self.log(1,i,j)
    def ccx(self,i,j,k):
        assert i!=j and i!=k and j!=k and self.occupied[i] and self.occupied[j] and self.occupied[k]
        self.v[k]^=self.v[i]&self.v[j];self.log(2,i,j,k)
    def cswap(self,i,j,k):
        assert i!=j and i!=k and j!=k and self.occupied[i] and self.occupied[j] and self.occupied[k]
        d=self.v[i]&(self.v[j]^self.v[k]);self.v[j]^=d;self.v[k]^=d;self.log(3,i,j,k)
    def sw(self,i,j):
        assert i!=j and self.occupied[i] and self.occupied[j]
        self.v[i],self.v[j]=self.v[j],self.v[i];self.log(4,i,j)
    def add(self,x,y):
        for i,j in zip(x,y,strict=True):self.cx(i,j)
    def mad(self,c,x,y):
        for i,j in zip(x,y,strict=True):self.ccx(c,i,j)
    def exchange(self,x,y,ctrl=None):
        for i,j in zip(x,y,strict=True):
            if ctrl is None:self.sw(i,j)
            else:self.cswap(ctrl,i,j)
    def pay(self,w,terms):
        # Every measurement sign is independent. Zero in every lane is mandatory.
        tab=[[] for _ in w]
        for src,m in terms:
            for i in lowbits(m):tab[i].append(src)
        for t,row in zip(w,tab,strict=True):
            assert self.occupied[t] and t>=840 and self.pending is None
            self.pending=self.v[t];self.v[t]=0;self.log(5,t);self.drop([t])
            for src in row:
                a=src[0];assert self.occupied[a]
                if len(src)==1:
                    self.pending^=self.v[a];self.log(6,a)
                else:
                    b=src[1];assert len(src)==2 and a!=b and self.occupied[b]
                    self.pending^=self.v[a]&self.v[b];self.log(7,a,b)
            assert self.pending==0,(self.label,t,self.pending.bit_count())
            self.pending=None;self.signs+=1
    def apply_terms(self,w,terms):
        for src,m in terms:
            if not m:continue
            k,*js=[w[q] for q in lowbits(m)]
            if len(src)==1:
                for t in (k,*js):self.cx(src[0],t)
            else:
                for j in js:self.cx(k,j)
                self.ccx(*src,k)
                for j in reversed(js):self.cx(k,j)
    def linear(self,x,w,cols):
        self.apply_terms(w,lin(x,cols))
    def product(self,x,y,w,ten=T6):
        assert len(set(x+y+w))==len(x)+len(y)+len(w)
        for a,b,m in ten:
            if not (a and b and m):continue
            u,*p=[x[q] for q in lowbits(a)]
            v,*q=[y[j] for j in lowbits(b)]
            k,*r=[w[j] for j in lowbits(m)]
            for j in p:self.cx(j,u)
            for j in q:self.cx(j,v)
            for j in r:self.cx(k,j)
            self.ccx(u,v,k)
            for j in reversed(r):self.cx(k,j)
            for j in reversed(q):self.cx(j,v)
            for j in reversed(p):self.cx(j,u)
    def create(self,n,terms):
        w=self.get(n)
        self.apply_terms(w,terms)
        return w
    @contextmanager
    def temp(self,n,terms):
        w=self.create(n,terms)
        yield w
        self.pay(w,terms)
    @contextmanager
    def both(self,a,b):
        with self.temp(1,[((a,b),1)]) as r:yield r[0]
    @contextmanager
    def neg(self,w):
        for x in w:self.x(x)
        yield
        for x in reversed(w):self.x(x)
    @contextmanager
    def chain(self,w):
        assert len(w)>0
        with ExitStack() as st:
            u=w[0]
            for t in w[1:]:u=st.enter_context(self.both(u,t))
            yield u
    def bound(self,i,old=None):
        # Coherent predicate [prefix_i == prefix_(i+1)]. Release by HMR.
        a,b=self.X[i][6:],self.X[i+1][6:]
        self.add(a,b)
        with self.neg(b),self.chain(b[:-1]) as h:
            if old is None:
                f,=self.get(1);self.ccx(h,b[-1],f)
            else:
                self.pay([old],[((h,b[-1]),1)]);f=None
        self.add(a,b)
        return f
    @contextmanager
    def active(self,eq,i,m):
        w=[eq[j] for j in range(i-1,i+m) if j in eq]
        with self.neg([eq[j] for j in (i-1,i+m-1) if j in eq]):
            if m==2:
                with self.chain(w) as h:yield h
            else:
                e,=self.get(1)
                with self.chain(w[:-1]) as h:self.ccx(h,w[-1],e)
                yield e
                with self.chain(w[:-1]) as h:self.pay([e],[((h,w[-1]),1)])
    def norm(self,w):
        a,b=w[:3],w[3:]
        t=self.get(3)
        self.product(a,b,t,T3)
        self.linear(a,t,forms(3,sq))
        self.linear(b,t,forms(3,lambda x:mul(C,sq(x))))
        z=self.create(3,qform(t,inv))
        return t,z
    def unnorm(self,w,t,z):
        self.pay(z,qform(t,inv))
        self.pay(t,qform(w,lambda x:mul(x,pw(x,8))))
    @contextmanager
    def inverse(self,w):
        # Norm into F8. Retain the output only, then recompute the norm to pay the HMR.
        t,z=self.norm(w)
        r=self.get(6)
        self.add(w[3:],w[:3])
        self.product(z,w[:3],r[:3],T3)
        self.add(w[3:],w[:3])
        self.product(z,w[3:],r[3:],T3)
        self.unnorm(w,t,z)
        yield r
        t,z=self.norm(w)
        self.pay(r,bill(z,w,lambda a,b:mul(a,pw(b,8))))
        self.unnorm(w,t,z)
    def shear(self,x,u,v):
        # v <- v + x*u, x in F64, u and v in F4096
        for j in (0,6):self.product(x,u[j:j+6],v[j:j+6])
    def scale(self,k,ki,w):
        for j in (0,6):
            q=w[j:j+6];u=self.get(6)
            self.product(k,q,u)
            self.exchange(q,u)
            self.pay(u,bill(ki,q,mul))
    def stats(self):
        assert len(self.free)==36==len(set(self.free)) and not any(self.v[840:])
        assert all(self.occupied[:840]) and not any(self.occupied[840:])
        assert self.pending is None and self.signs==self.op['HMR']
        assert sum(self.segment.values())==self.op['CCX']+self.op['CSWAP']
        return dict(T=sum(self.segment.values()),segments=dict(self.segment),Q=self.peak,ops=dict(self.op),
                    checked_independent_HMR=self.signs*self.n,unpaid=0,ledger_sha256=self.sha.hexdigest())

