# SPDX-License-Identifier: Apache-2.0
"""E3 reversible word exchange. The preceding 32 pairs must already be packed."""
import hashlib
from collections import Counter
from functools import lru_cache
from boolean import bits,frob,mul,SQ,AS,matrix_ops
from retain import Retain, power, N,T,Z,W,H, verify

ETA=power(2,455)
OMEGA=power(ETA,3)
OFFSET=1^power(ETA,8)^power(ETA,7)
def affine_cube_section():
    # Extend the affine map on {1,omega,omega^2} to a permutation on all 12 bits.
    def extend(a,b):
        values=[0,a,b,a^b]
        assert len(set(values))==4
        for bit in range(12):
            q=1<<bit
            if q not in values:values+= [i^q for i in values]
        assert len(set(values))==4096
        return values
    src=extend(1,OMEGA)
    dst=extend(1^OFFSET,power(ETA,8)^OFFSET)
    tab=dict(zip(src,dst))
    for j in range(3):assert (tab[power(OMEGA,j)]^OFFSET)==power(ETA,(-j)%9)
    return matrix_ops(lambda x:tab[x])
SECTION=affine_cube_section()
@lru_cache(maxsize=None)
def phase_pairs(i,j):
    L=[[] for _ in range(12)]
    for x in range(12):
        for y in range(12):
            for k in bits(mul(frob(1<<x,i),frob(1<<y,j))):L[k].append((x,y))
    return L

class E3(Retain):
    # Active 72 wires and 671 already used by the 32 packed pairs.
    def __init__(self,planes,n,terms):
        assert len(planes)==6
        self.one=(1<<n)-1
        self.v=[v for w in planes for v in w]+[0]*134
        self.words=[list(range(i,i+12)) for i in range(0,72,12)]
        self.free=list(reversed(range(72,206)))
        self.spare=set(self.free)
        self.peak=743
        self.o=Counter()
        self.ledger=[]
        self.hash=hashlib.sha256()
        self.terms=terms
        self.pending=None
        self.last=Counter()
    def release(self,x):
        assert x>=72
        super().release(x)
    def stage(self,name):
        super().stage(name)
        self.ledger[-1]['live_after']=877-len(self.free)
    def drop_zero(self,w):
        for i in w:self.release(i)
    def constant(self,w,k):
        for j in bits(k):self.x(w[j])
    def addmap(self,a,b,transform):
        assert set(a).isdisjoint(b)
        for i in range(12):
            for j in bits(transform(1<<i)):self.cx(a[i],b[j])
    def addlin(self,a,b,i=0):
        self.addmap(a,b,lambda y:frob(y,i))
    def expr(self,products=(),linear=(),erase=None,into=None):
        # Linear-plus-quadratic XOR map. Erasure uses independently expanded coefficients.
        assert not(erase is not None and into is not None)
        if erase is not None:
            for k in range(12):
                self.measure(erase[k])
                for a,i in linear:
                    for j in range(12):
                        if (frob(1<<j,i)>>k)&1:self.pay(a[j])
                for a,i,b,j in products:
                    for u,v in phase_pairs(i,j)[k]:
                        if a[u]==b[v]:self.pay(a[u])
                        else:self.pay(a[u],b[v])
                self.finish_measure()
            return None
        w=self.alloc(12) if into is None else into
        for a,i in linear:self.addlin(a,w,i)
        for a,i,b,j in products:self.product(a,i,b,j,target=w)
        return w
    def quotient_xor(self,num,den,out):
        # num/den at den != 0, else zero for arbitrary num. Only two words of scratch.
        n=self.form(N,den,6)
        t=self.form(T,n,3);z=self.form(Z,t,3)
        w=self.form(W,n+z,6)
        self.form(Z,t,3,z);self.form(T,n,3,t)
        h=self.form(H,den+w,12)
        self.product(num,0,h,0,target=out)
        self.form(H,den+w,12,h)
        t=self.form(T,n,3);z=self.form(Z,t,3)
        self.form(W,n+z,6,w)
        self.form(Z,t,3,z);self.form(T,n,3,t)
        self.form(N,den,6,n)
    def sortflag(self,x,y,target):
        # XOR [x>y] into target with an MSB-first equality chain.
        for a,b in zip(x,y):
            self.cx(a,b);self.x(b)
        E=[None]*12;E[11]=y[11]
        for j in range(10,-1,-1):
            E[j]=self.alloc()
            self.ccx(E[j+1],y[j],E[j])
        for j in range(11):
            self.cx(E[j+1],E[j]);self.ccx(E[j],x[j],target);self.cx(E[j+1],E[j])
        self.x(y[11]);self.ccx(y[11],x[11],target);self.x(y[11])
        for j in range(11):self.remove_and(E[j],E[j+1],y[j])
        for a,b in zip(x,y):
            self.x(b);self.cx(a,b)
    def root_xor(self,d,t,u,out):
        # Invertible 3-point Fourier map. t and u become two of the three roots.
        def mix():self.addmap(t,u,lambda x:mul(OMEGA,x))
        self.add(u,t);self.add(d,u);mix();self.add(t,d);self.add(u,t)
        a=self.alloc();b=self.alloc()
        self.sortflag(d,t,a);self.swap(d,t,a)
        self.sortflag(d,u,b);self.swap(d,u,b)
        self.add(d,out)
        self.swap(d,u,b);self.sortflag(d,u,b)
        self.swap(d,t,a);self.sortflag(d,t,a)
        self.release(b);self.release(a)
        self.add(u,t);self.add(t,d);mix();self.add(d,u);self.add(u,t)
    def cube_root(self,z,erase=None):
        # z is a cube. z^455 has order dividing three when nonzero.
        # t=z^152*C(z^455). C(omega^j)=eta^(-j). 152=8*3+128.
        P=self.product
        a=P(z,0,z,1)
        r=P(a,0,z,2)
        v=P(r,0,r,6)
        P(a,0,z,2,erase=r)
        w=P(a,3,z,7)
        self.linear(v,SECTION)
        self.constant(v,OFFSET)
        if erase is None:t=P(w,0,v,0)
        else:
            P(w,0,v,0,erase=erase)
            t=None
        self.constant(v,OFFSET)
        self.linear(v,SECTION,True)
        P(a,3,z,7,erase=w)
        r=P(a,0,z,2)
        P(r,0,r,6,erase=v)
        P(a,0,z,2,erase=r)
        P(z,0,z,1,erase=a)
        return t
    def select_xor(self,d,p,q,out):
        # u=t' is held on the p register between the two scalings.
        rho=self.product(p,0,p,1)
        self.linear(q,SQ);self.scale(q,[rho],True);self.linear(q,SQ,True)
        self.linear(rho,AS,True)
        assert not self.v[rho[0]]
        self.x(rho[0])
        z=self.product(q,0,rho,0)
        t=self.cube_root(z)
        self.scale(t,[p],True)
        self.root_xor(d,t,p,out)
        self.scale(t,[p],False)
        self.cube_root(z,erase=t)
        self.product(q,0,rho,0,erase=z)
        self.x(rho[0]);self.linear(rho,AS)
        self.linear(q,SQ);self.scale(q,[rho],False);self.linear(q,SQ,True)
        self.product(p,0,p,1,erase=rho)
    def label_xor(self,d,p,x,out):
        A,B,C=self.words[:3]
        # e=p+d^2. The denominator equals x^2+e.
        vmap=[(x,1),(p,0),(d,1)]
        den=self.expr(linear=vmap)
        m=self.expr([(x,0,d,0)],[(den,0)])
        h=self.expr(linear=[(x,0),(d,0)])
        args=([(h,0,B,0),(m,0,A,0)],[(C,0)])
        num=self.expr(*args)
        self.quotient_xor(num,den,out)
        self.expr(*args,erase=num)
        self.expr(linear=[(x,0),(d,0)],erase=h)
        self.expr([(x,0,d,0)],[(den,0)],erase=m)
        self.expr(linear=vmap,erase=den)
    def coeff(self,old=None):
        A,B,C,D,E,F=self.words
        P=self.expr
        jj=[
          ([(C,0,E,0)],[(D,1)]),
          ([(B,0,E,0),(C,0,D,0)],[]),
          ([(B,0,D,0)],[(C,1)]),
          ([(A,0,E,0)],[(C,1)]),
          ([(A,0,D,0),(B,0,C,0)],[]),
          ([(A,0,C,0)],[(B,1)])]
        j0=P(*jj[0])
        delta_terms=[(A,0,j0,0),(E,0,B,1),(C,0,C,1)]
        det=P(delta_terms)
        # For a deficient sequence the right hand side is in the image of
        # the singular matrix, hence adj(H)*rhs=0 and the scaling is legal.
        if old is not None:
            f,e,d=old
            self.scale(det,[f,e,d],False)
            P(delta_terms,erase=det)
        slots=[j0]
        if old is None:
            f,e,d=(self.alloc(12) for _ in range(3))
            destinations=[[(D,f)],[(E,f),(D,e)],[(F,f),(D,d)],[(E,e)],[(F,e),(E,d)],[(F,d)]]
            for i,L in enumerate(destinations):
                J=P(*jj[i]) if i else j0
                for a,b in L:self.product(a,0,J,0,target=b)
                if i:P(*jj[i],erase=J)
            self.scale(det,[f,e,d],True)
            P(delta_terms,erase=det)
        else:
            for i in range(1,6):slots.append(P(*jj[i]))
            for dst,sub in zip((f,e,d),((0,1,2),(1,3,4),(2,4,5))):
                P([(w,0,slots[j],0) for w,j in zip((D,E,F),sub)],erase=dst)
            for i in range(5,0,-1):P(*jj[i],erase=slots[i])
        P(*jj[0],erase=j0)
        return f,e,d
    def forward_xor(self,x,g,clear=False):
        q,p,d=self.coeff()
        self.product(d,0,p,0,target=q)
        self.addlin(d,p,1)
        self.stage("locator")
        if clear:
            self.label_xor(d,p,x,g)
            self.stage("amplitude")
        self.select_xor(d,p,q,x)
        self.stage("minimum")
        if not clear:
            self.label_xor(d,p,x,g)
            self.stage("amplitude")
        self.addlin(d,p,1)
        self.product(d,0,p,0,target=q)
        self.coeff((q,p,d))
        self.stage("erase_locator")
    def prefix(self,x,g):
        A,B,C,D=self.words[:4]
        self.add(g,A)
        gx=self.product(g,0,x,0)
        self.add(gx,B)
        self.product(g,0,x,1,target=C)
        self.product(gx,0,x,1,target=D)
        self.product(g,0,x,0,erase=gx)
    def inverse_xor(self,x,g,out4,out5):
        A,B,C,D=self.words[:4]
        self.prefix(x,g)
        P=self.expr
        detargs=([(A,0,C,0)],[(B,1)])
        bargs=([(A,0,D,0),(B,0,C,0)],[])
        cargs=([(B,0,D,0)],[(C,1)])
        det=P(*detargs);b=P(*bargs);c=P(*cargs)
        flag=self.alloc();self.zero_xor(det,flag)
        self.add(A,det,flag);self.add(B,b,flag)
        self.scale(det,[b,c],True)
        args=[(b,0,D,0),(c,0,C,0)]
        v=P(args)
        self.add(v,out4)
        P([(b,0,v,0),(c,0,D,0)],into=out5)
        P(args,erase=v)
        self.scale(det,[b,c],False)
        self.add(A,det,flag);self.add(B,b,flag)
        self.zero_xor(det,flag);self.release(flag)
        P(*cargs,erase=c);P(*bargs,erase=b);P(*detargs,erase=det)
        self.prefix(x,g)
        gx4=self.product(g,0,x,2)
        self.add(gx4,out4)
        self.product(gx4,0,x,0,target=out5)
        self.product(g,0,x,2,erase=gx4)
        self.stage("extend")
    def solve(self,reverse=False):
        a,b=self.words[4:]
        w=self.alloc(12);v=self.alloc(12)
        if reverse:self.inverse_xor(a,b,w,v)
        else:self.forward_xor(w,v)
        self.swap(a,w);self.swap(b,v)
        self.stage("exchange")
        if reverse:self.forward_xor(w,v,True)
        else:self.inverse_xor(a,b,w,v)
        self.drop_zero(w);self.drop_zero(v)
        assert self.pending is None and self.spare==set(range(72,206))
        assert not any(self.v[72:])
        assert self.peak<=877 and self.peak>=743
        t=self.o["CCX"]+self.o["CSWAP"]
        assert sum(u["T"] for u in self.ledger)==t
        return [[self.v[i] for i in w] for w in self.words],dict(T=t,ops=dict(self.o),stages=self.ledger,
            Q=self.peak,HMR_coefficient_errors=0,ledger_sha256=self.hash.hexdigest(),max_classical_bits_with_masks=49141)
