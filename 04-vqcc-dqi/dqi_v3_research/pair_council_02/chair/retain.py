# SPDX-License-Identifier: Apache-2.0
"""Retain norm and inverse norm across a batch of conditional multiplications.
Ordinary field towers and bilinear interpolation. This is a scheduling change.
"""
from functools import lru_cache
from boolean import mul,frob,bits
from two import E2
def power(a,e):
    y=1
    while e:
        if e&1:y=mul(y,a)
        e>>=1;a=mul(a,a)
    return y
def div(a,b):
    assert b
    return mul(a,power(b,4094))
def pivot(a,q):
    b=div(a,a^power(a,q))
    assert b^power(b,q)==1
    return b
def mix(mask,base):
    r=0
    for j in bits(mask):r^=base[j]
    return r
def basis(B):
    t={mix(i,B):i for i in range(1<<len(B))}
    assert len(t)==1<<len(B)
    return t
a2=power(2,1365)
a3=power(2,585)
a6=power(2,65)
c=pivot(2,64)
b=pivot(a6,8)
B2=[1,a2]
B3=[1,a3,mul(a3,a3)]
B6=B3+[mul(b,i) for i in B3]
B12=[1<<i for i in range(12)]
D2,D3,D6=basis(B2),basis(B3),basis(B6)
def split(v,t,q):
    hi=v^power(v,q)
    return v^mul(hi,t),hi
# Quadratic program entries (first linear form, second form or 0 for linear, destination mask).
def put(prog,a,b,w):
    if not w or not a:return
    if a==b:b=0
    prog.append((a,b,w))
def small(P,U,V,B,lookup,post):
    bars=[]
    for vals in (U,V):
        bars.append([sum(1<<i for i,v in enumerate(vals) if (lookup[v]>>j)&1) for j in range(len(B))])
    A,C=bars
    diag=[mul(v,v) for v in B]
    for i in range(len(B)):
        for j in range(i):
            z=mul(B[i],B[j])
            diag[i]^=z;diag[j]^=z
            assert (A[i]^A[j]) and (C[i]^C[j])
            put(P,A[i]^A[j],C[i]^C[j],post(z))
    for j,v in enumerate(diag):
        assert A[j] and C[j]
        put(P,A[j],C[j],post(v))
Bext=[mul(x,power(a6,j)) for j in range(3) for x in B2]
Dext=basis(Bext)
def m6(P,U,V,post):
    # Degree two over GF(4). Four finite points plus the leading coefficient.
    def image(x,z):
        d=Dext[x]
        def coeff(i):return mix((d>>(2*i))&3,B2)
        if z is None:return coeff(2)
        return coeff(0)^mul(z,coeff(1)^mul(z,coeff(2)))
    for z in [*D2,None]:
        weight=1
        for y in D2:
            if z==y:continue
            weight=mul(weight,a6^y)
            if z is not None:weight=div(weight,z^y)
        small(P,[image(u,z) for u in U],[image(v,z) for v in V],B2,D2,lambda w:post(mul(weight,w)))
def norm(B,t,q,D,make):
    P=[]
    U,V=map(list,zip(*(split(v,t,q) for v in B)))
    make(P,U,V,lambda w:D[w])
    for i,(l,h) in enumerate(zip(U,V)):
        put(P,1<<i,0,D[mul(l,l)^mul(mul(t,t)^t,mul(h,h))])
    return P
def inv3():
    P=[]
    for i,x in enumerate(B3):
        put(P,1<<i,0,D3[power(x,6)])
        for j in range(i):
            y=B3[j]
            put(P,1<<i,1<<j,D3[power(x^y,6)^power(x,6)^power(y,6)])
    return P
def conjugate(B,K,D,t,q,make):
    P=[]
    a,b=map(list,zip(*(split(power(v,q),t,q) for v in B)))
    v=[0]*len(B)+K
    make(P,a+[0]*len(K),v,lambda w:D[w] if D else w)
    make(P,b+[0]*len(K),v,lambda w:D[mul(t,w)] if D else mul(t,w))
    return P
def m3(P,U,V,post):small(P,U,V,B3,D3,post)
N=norm(B12,c,64,D6,m6)
T=norm(B6,b,8,D3,m3)
Z=inv3()
W=conjugate(B6,B3,D6,b,8,m3)
H=conjugate(B12,B6,None,c,64,m6)
def eval_form(prog,x):
    val=0
    for a,b,y in prog:
        if ((x&a).bit_count()&1) and (b==0 or (x&b).bit_count()&1):val^=y
    return val
def verify():
    counts=[sum(bool(b) for _,b,_ in P) for P in [N,T,Z,W,H]]
    assert counts==[15,6,3,12,30],counts
    for x in range(4096):
        n=eval_form(N,x);t=eval_form(T,n);z=eval_form(Z,t);w=eval_form(W,n|(z<<6));h=eval_form(H,x|(w<<12))
        assert mix(n,B6)==power(x,65)
        assert mix(t,B3)==power(mix(n,B6),9)
        assert mix(z,B3)==power(mix(t,B3),6)
        assert mix(w,B6)==power(mix(n,B6),62)
        assert h==power(x,4094)
    return counts

@lru_cache(maxsize=None)
def pivots(a,b):
    p=(a&-a).bit_length()-1
    change=[(i,p) for i in range(a.bit_length()) if i!=p and (a>>i)&1]
    if not b:return (p,None,change)
    if (b>>p)&1:b^=a^(1<<p)
    q=next(j for j in range(b.bit_length()) if j!=p and (b>>j)&1)
    change.extend((i,q) for i in range(b.bit_length()) if i!=q and (b>>i)&1)
    return p,q,change

class Retain(E2):
    def form(self,prog,w,k,erase=None):
        out=self.alloc(k) if erase is None else erase
        assert set(w).isdisjoint(out)
        for j in (range(k) if erase is not None else (None,)):
            if j is not None:self.measure(out[j])
            for a,b,c in prog:
                if j is not None and not ((c>>j)&1):continue
                l,r,prep=pivots(a,b)
                for x,y in prep:self.cx(w[x],w[y])
                if j is None:
                    d=bits(c)
                    for i in d[1:]:self.cx(out[d[0]],out[i])
                    if r is None:self.cx(w[l],out[d[0]])
                    else:self.ccx(w[l],w[r],out[d[0]])
                    for i in d[1:]:self.cx(out[d[0]],out[i])
                else:self.pay(w[l],None if r is None else w[r])
                for x,y in reversed(prep):self.cx(w[x],w[y])
            if j is not None:self.finish_measure()
        return out
    def scale(self,d,targets,divide,ctrl=None):
        n=self.form(N,d,6)
        def low():
            t=self.form(T,n,3)
            return t,self.form(Z,t,3)
        def undo(t,z):
            self.form(Z,t,3,z)
            self.form(T,n,3,t)
        t,z=low()
        w=self.form(W,n+z,6)
        undo(t,z)
        h=self.form(H,d+w,12)
        # Now 24 live temporary wires. Reuse 12 more for each transfer.
        zmask=self.one if ctrl is None else self.v[ctrl]
        for j in d:zmask&=self.one^self.v[j]
        for v in targets:
            assert all(not (self.v[j]&zmask) for j in v)
            first=h if divide else d
            temp=self.product(first,0,v,0)
            self.swap(v,temp,ctrl)
            if ctrl is not None:self.swap(d,h,ctrl)
            payer=first if ctrl is not None else (d if divide else h)
            self.product(payer,0,v,0,erase=temp)
            if ctrl is not None:self.swap(d,h,ctrl)
        self.form(H,d+w,12,h)
        t,z=low()
        self.form(W,n+z,6,w)
        undo(t,z)
        self.form(N,d,6,n)
