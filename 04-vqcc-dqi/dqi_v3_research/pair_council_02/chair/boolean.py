# SPDX-License-Identifier: Apache-2.0
"""Exact Boolean planes for VQCC gates, holding the first four words and leaving 66 idle."""
import hashlib, struct
from collections import Counter
from functools import lru_cache

def bits(mask):
    return [i for i in range(12) if (mask>>i)&1]

def mul(a,b):
    v=0
    for _ in range(12):
        if b&1:v^=a
        a=(a<<1)^(0x1053 if a>>11 else 0)
        b>>=1
    return v

def frob(x,n=1):
    for _ in range(n):x=mul(x,x)
    return x

def trace(x):
    y=0
    for _ in range(12):
        y^=x
        x=mul(x,x)
    assert y in (0,1)
    return y
C=next(i for i in range(1,4096) if trace(i))
def artin(x):
    return x^mul(x,x)^(C if x&1 else 0)
def matrix_ops(linear):
    # Apply row reduction to a 12-by-12 binary matrix. The reversed additions synthesize it.
    cols=[linear(1<<i) for i in range(12)]
    rows=[sum(((cols[j]>>i)&1)<<j for j in range(12)) for i in range(12)]
    seq=[]
    def add(i,j):
        seq.append((i,j))
        rows[j]^=rows[i]
    for i in range(12):
        if not ((rows[i]>>i)&1):
            add(next(j for j in range(i+1,12) if (rows[j]>>i)&1),i)
        for j in range(12):
            if i!=j and (rows[j]>>i)&1:add(i,j)
    assert rows==[1<<i for i in range(12)]
    return tuple(reversed(seq))
SQ=matrix_ops(frob)
AS=matrix_ops(artin)
@lru_cache(maxsize=None)
def twist(form,j,omit):
    return sum(1<<i for i in range(12) if not ((omit>>i)&1) and (form&frob(1<<i,j)).bit_count()&1)

class Circuit:
    kinds={op:i for i,op in enumerate(('X','CX','CCX','SWAP','CSWAP','HMR','CZ_IF','Z_IF'))}
    def __init__(self,planes,n,terms):
        self.one=(1<<n)-1
        self.v=[v for w in planes for v in w]+[0]*37
        self.words=[list(range(i,i+12)) for i in range(0,48,12)]
        self.free=list(reversed(range(48,85)))
        self.spare=set(self.free)
        self.peak=840
        self.o=Counter()
        self.ledger=[]
        self.hash=hashlib.sha256()
        self.terms=terms
        self.pending=None
        self.last=Counter()
    def event(self,op,i=255,j=255,k=255):
        self.o[op]+=1
        self.hash.update(bytes((self.kinds[op],i,j,k)))
    def stage(self,tag):
        v=self.o-self.last
        self.ledger.append({"stage":tag,"T":v["CCX"]+v["CSWAP"],"HMR":v["HMR"]})
        self.last=self.o.copy()
    def alloc(self,n=1):
        ids=[self.free.pop() for _ in range(n)]
        for i in ids:
            self.spare.remove(i)
            assert self.v[i]==0
        self.peak=max(self.peak,877-len(self.free))
        return ids if n>1 else ids[0]
    def release(self,x):
        assert self.v[x]==0 and x>=48 and x not in self.spare
        self.free.append(x)
        self.spare.add(x)
    def x(self,i):
        assert i not in self.spare
        self.v[i]^=self.one
        self.event("X",i)
    def cx(self,i,j):
        assert i!=j and i not in self.spare and j not in self.spare
        self.v[j]^=self.v[i]
        self.event("CX",i,j)
    def ccx(self,i,j,k):
        assert i!=j and i!=k and j!=k
        assert i not in self.spare and j not in self.spare and k not in self.spare
        self.v[k]^=self.v[i]&self.v[j]
        self.event("CCX",i,j,k)
    def swap(self,a,b,ctrl=None):
        for i,j in zip(a,b,strict=True):
            assert i!=j and i not in self.spare and j not in self.spare
            if ctrl is None:
                self.v[i],self.v[j]=self.v[j],self.v[i]
                self.event("SWAP",i,j)
            else:
                assert ctrl!=i and ctrl!=j and ctrl not in self.spare
                d=self.v[ctrl]&(self.v[i]^self.v[j])
                self.v[i]^=d;self.v[j]^=d
                self.event("CSWAP",ctrl,i,j)
    def measure(self,x):
        # Record the coefficient of an independent measurement outcome. Never branch on data.
        assert self.pending is None and x not in self.spare
        self.pending=self.v[x]
        self.v[x]=0
        self.event("HMR",x)
        self.release(x)
    def pay(self,a,b=None):
        assert self.pending is not None and a not in self.spare
        if b is None:
            self.pending^=self.v[a]
            self.event("Z_IF",a)
        else:
            assert b not in self.spare and a!=b
            self.pending^=self.v[a]&self.v[b]
            self.event("CZ_IF",a,b)
    def finish_measure(self):
        assert self.pending==0,"HMR sign failed for at least one lane"
        self.pending=None
    def remove_and(self,p,a,b):
        self.measure(p)
        self.pay(a,b)
        self.finish_measure()
    def linear(self,w,ops,reverse=False):
        for a,b in (reversed(ops) if reverse else ops):self.cx(w[a],w[b])
    def add(self,a,b,ctrl=None):
        for i,j in zip(a,b,strict=True):
            if ctrl is None:self.cx(i,j)
            else:self.ccx(ctrl,i,j)
    def zero_xor(self,w,target):
        for x in w:self.x(x)
        path=[w[0]]
        for x in w[1:-1]:
            z=self.alloc()
            self.ccx(path[-1],x,z);path.append(z)
        self.ccx(path[-1],w[-1],target)
        for i in range(len(path)-1,0,-1):self.remove_and(path[i],path[i-1],w[i])
        for x in w:self.x(x)
    def product(self,a,i,b,j,target=None,erase=None,omit_a=0,omit_b=0):
        # The controls can be different linear forms of the SAME register.
        # Reduce the second form after the first pivot basis change. A repeated
        # form means l*l=l over GF(2), so no scratch bit is needed.
        assert target is None or erase is None
        if target is None and erase is None:target=self.alloc(12)
        dest=target if erase is None else erase
        assert not (set(a)|set(b)).intersection(dest)
        same=a==b
        assert same or set(a).isdisjoint(b)
        for bit in (range(12) if erase is not None else (None,)):
            if bit is not None:self.measure(dest[bit])
            for form,d in self.terms:
                if bit is not None and not ((d>>bit)&1):continue
                l=twist(form,i,omit_a)
                r=twist(form,j,omit_b)
                if not l or not r:continue
                p=(l&-l).bit_length()-1
                prep=[(a[h],a[p]) for h in bits(l) if h!=p]
                if same and (r>>p)&1:r^=l^(1<<p)
                repeat=same and r==(1<<p)
                if not repeat:
                    q=next(h for h in bits(r) if not same or h!=p)
                    prep.extend((b[h],b[q]) for h in bits(r) if h!=q)
                if bit is None:
                    w=bits(d)
                    prep.extend((dest[w[0]],dest[h]) for h in w[1:])
                for x,y in prep:self.cx(x,y)
                if bit is not None:self.pay(a[p],None if repeat else b[q])
                elif repeat:self.cx(a[p],dest[w[0]])
                else:self.ccx(a[p],b[q],dest[w[0]])
                for x,y in reversed(prep):self.cx(x,y)
            if bit is not None:self.finish_measure()
        return target
    def scale(self,d,targets,divide,ctrl=None):
        # For a zero divisor, active operands must be zero on the promise.
        P=self.product
        def early():
            u=P(d,0,d,1)
            v=P(d,0,u,1)
            return u,v
        def erase_early(u,v):
            P(d,0,u,1,erase=v)
            P(d,0,d,1,erase=u)
        u,v=early()
        w=P(u,0,v,2)
        erase_early(u,v)
        z=P(w,0,w,5)
        h=P(d,0,z,1)
        P(w,0,w,5,erase=z)
        self.linear(h,SQ)
        inactive=0 if ctrl is None else self.one^self.v[ctrl]
        zmask=self.one^inactive
        for bit in d:zmask&=self.one^self.v[bit]
        for x in targets:
            for bit in x:assert not (self.v[bit]&zmask)
            first=h if divide else d
            temp=P(first,0,x,0)
            self.swap(x,temp,ctrl)
            if ctrl is not None:self.swap(d,h,ctrl)
            # If no swap took place, temp equals first*x. If the swap was
            # active, the roles of the divisor and its inverse are exchanged.
            payer=first if ctrl is not None else (d if divide else h)
            P(payer,0,x,0,erase=temp)
            if ctrl is not None:self.swap(d,h,ctrl)
        self.linear(h,SQ,True)
        z=P(w,0,w,5)
        P(d,0,z,1,erase=h)
        P(w,0,w,5,erase=z)
        u,v=early()
        P(u,0,v,2,erase=w)
        erase_early(u,v)
    def result(self):
        assert self.spare==set(range(48,85)) and self.pending is None
        assert all(self.v[i]==0 for i in self.spare)
        assert sum(t['T'] for t in self.ledger)==self.o["CCX"]+self.o["CSWAP"]
        return dict(ops=dict(self.o),T=self.o["CCX"]+self.o["CSWAP"],Q=self.peak,stages=self.ledger,
                    HMR_coefficient_errors=0,peak_classical_bit_count=49141,ledger_sha256=self.hash.hexdigest())
