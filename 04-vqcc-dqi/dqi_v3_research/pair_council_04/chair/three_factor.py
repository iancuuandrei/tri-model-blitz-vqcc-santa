# SPDX-License-Identifier: Apache-2.0
"""Canonical F3, including the double zero case. Gate layer on the R3 packed frontier."""
from pathlib import Path
import numpy as np
import sys,json,hashlib
BASE=Path(__file__).resolve().parents[1]
OLD=BASE.parent/'pair_council_03'
TWO=BASE.parent/'pair_council_02'
sys.path.insert(0,str(TWO/'chair'))
from check import pack,vmul,weighted,terms
from boolean import mul,AS
from cubic import E3,OMEGA
from narrow_cubic import SECTION_PRODUCT
from retain import N,T,Z,W,H
from collections import Counter

class F3(E3):
    """The three low moments and 687 bits of packed state are spectators."""
    def __init__(self,a,n):
        assert len(a)==3
        super().__init__(a+[[0]*12 for i in range(3)],n,terms)
        self.free=list(reversed(range(72,189)))
        self.spare=set(self.free);self.v=self.v[:189];self.peak=759
    def alloc(self,n=1):
        assert len(self.free)>=n
        w=[self.free.pop() for _ in range(n)]
        for x in w:
            assert self.v[x]==0
            self.spare.remove(x)
        self.peak=max(self.peak,876-len(self.free))
        return w[0] if n==1 else w
    def stage(self,title):
        super().stage(title)
        self.ledger[-1]['live_after']=876-len(self.free)
    def report(self):
        assert self.pending is None and self.spare==set(range(72,189))
        assert not any(self.v[36:])
        assert self.peak<=876
        assert sum(v["T"] for v in self.ledger)==self.o["CCX"]+self.o["CSWAP"]
        return dict(Q=self.peak,base=759,T=self.o["CCX"]+self.o["CSWAP"],ops=dict(self.o),
             stages=self.ledger,ledger_sha256=self.hash.hexdigest(),HMR_unpaid=0)
    def inversion(self,x):
        n=self.form(N,x,6)
        t=self.form(T,n,3);z=self.form(Z,t,3)
        w=self.form(W,n+z,6)
        self.form(Z,t,3,z);self.form(T,n,3,t)
        h=self.form(H,x+w,12)
        return n,w,h
    def clear_inv(self,x,n,w,h):
        self.form(H,x+w,12,h)
        t=self.form(T,n,3);z=self.form(Z,t,3)
        self.form(W,n+z,6,w)
        self.form(Z,t,3,z);self.form(T,n,3,t);self.form(N,x,6,n)
    def larger(self,x,y,target):
        # Carry out of x + complement(y), using dirty in-place majority gates.
        # The clean carry starts at zero. Reverse every temporary change.
        c=self.alloc()
        for v in y:self.x(v)
        for j in range(12):
            p=x[j-1] if j else c
            self.cx(x[j],y[j]);self.cx(x[j],p)
            if j<11:self.ccx(p,y[j],x[j])
            else:self.cx(x[j],target);self.ccx(p,y[j],target)
        for j in reversed(range(12)):
            p=x[j-1] if j else c
            if j<11:self.ccx(p,y[j],x[j])
            self.cx(x[j],p);self.cx(x[j],y[j])
        for v in y:self.x(v)
        self.release(c)
    def max_xor(self,d,t,u,out):
        # Binary-linear Fourier transform over the three cube roots of unity.
        def mix():self.addmap(t,u,lambda x:mul(OMEGA,x))
        self.add(u,t);self.add(d,u);mix();self.add(t,d);self.add(u,t)
        flag=self.alloc();other=self.alloc()
        self.larger(t,d,flag);self.swap(d,t,flag)
        self.larger(u,d,other)
        self.add(d,out);self.add(d,u);self.add(u,out,other);self.add(d,u)
        self.larger(u,d,other);self.swap(d,t,flag);self.larger(t,d,flag)
        self.release(other);self.release(flag)
        self.add(u,t);self.add(t,d);mix();self.add(d,u);self.add(u,t)
    def select(self,d,P,q,out):
        # The reciprocal of zero is zero. P may be nonzero at q=0.
        mul2=self.product
        j=mul2(P,0,P,1)
        n,w,h=self.inversion(q)
        rho=mul2(j,0,h,1)
        self.linear(rho,AS,True)
        assert not self.v[rho[0]]
        self.x(rho[0])
        z=mul2(rho,0,q,0)
        self.x(rho[0]);self.linear(rho,AS)
        mul2(j,0,h,1,erase=rho);self.clear_inv(q,n,w,h)
        mul2(P,0,P,1,erase=j)
        self.stage("Artin-Schreier")
        a=mul2(z,0,z,1)
        r=mul2(a,0,z,2)
        v=self.form(N,r,6)
        y=mul2(a,3,z,7)
        t=self.form(SECTION_PRODUCT,y+v,12)
        n,w,h=self.inversion(t)
        u=mul2(P,0,h,0)
        self.stage("retained cube and quotient")
        self.max_xor(d,t,u,out)
        self.stage("maximum")
        mul2(P,0,h,0,erase=u)
        self.clear_inv(t,n,w,h)
        self.form(SECTION_PRODUCT,y+v,12,erase=t)
        mul2(a,3,z,7,erase=y)
        self.form(N,r,6,erase=v)
        mul2(a,0,z,2,erase=r)
        mul2(z,0,z,1,erase=a)
        # Recompute the normalization so each bit of z can be HMR-paid.
        # Alternative cleanup can be substituted in the subclass.
        self.clear_z(P,q,z)
        self.stage("cleanup")
    def clear_z(self,P,q,z):
        j=self.product(P,0,P,1)
        n,w,h=self.inversion(q)
        rho=self.product(j,0,h,1)
        self.linear(rho,AS,True);assert not self.v[rho[0]]
        self.x(rho[0]);self.product(rho,0,q,0,erase=z)
        self.x(rho[0]);self.linear(rho,AS)
        self.product(j,0,h,1,erase=rho);self.clear_inv(q,n,w,h)
        self.product(P,0,P,1,erase=j)
    def solve(self,reverse=False):
        A,B,C=self.words[:3]
        if not reverse:
            q,P,d=A,B,C
            self.product(d,0,P,0,target=q);self.addlin(d,P,1)
            c=self.alloc(12)
            self.stage("depress")
            self.select(d,P,q,c)
            self.add(c,d)  # d now holds s
            clean=self.alloc(12);self.swap(q,clean)
            self.addlin(d,P,1);self.product(d,0,P,0,erase=clean)
            self.addlin(c,P,1);self.product(d,0,c,0,target=P)
            self.swap(q,d);self.swap(d,c);self.drop_zero(c)
        else:
            s,P,c=A,B,C
            self.product(s,0,c,0,target=P);self.addlin(c,P,1)
            q=self.product(s,0,P,0)
            self.addlin(s,P,1);self.add(c,s) # s is d
            self.stage("recover depressed coefficients")
            self.select(s,P,q,c)
            assert all(not self.v[i] for i in c)
            self.addlin(s,P,1);self.product(s,0,P,0,target=q)
            self.swap(s,c);self.swap(s,q);self.drop_zero(q)
        self.stage("finish")
        return [[self.v[i] for i in v] for v in self.words[:3]],self.report()

def samples(fast):
    raw=weighted(full=True) if not fast else None
    if not fast:
        assert hashlib.sha256(raw.tobytes()).hexdigest()==json.loads((OLD/"RESULTS.json").read_text(encoding="utf-8-sig"))["VERIFIED"]["shared_fixture_sha256"]
    v=np.arange(1,4096,dtype=np.uint16)
    z=np.zeros_like(v)
    y=np.where(v==1,2,1).astype(np.uint16)
    w=vmul(v,np.full_like(v,OMEGA))
    ex=np.vstack([np.zeros((1,3),np.uint16),np.column_stack([z,z,v]),np.column_stack([z,v,y]),
        np.column_stack([v,w,w^v]),np.column_stack([v,y,v^y])])
    ex.sort(axis=1)
    if fast:return ex
    return np.vstack([raw[:,32:35],ex])
def vectors(x):
    a,b,c=x.T;s=a^b;p=vmul(a,b)
    d=s^c;e=p^vmul(s,c);f=vmul(p,c)
    return np.column_stack([f,e,d]),np.column_stack([s,p,c])
def execute(cls,x):
    inp,expected=vectors(x)
    n=len(x);in0=pack(inp);goal=pack(expected)
    out,fw=cls(in0,n).solve()
    assert out==goal
    back,bw=cls(out,n).solve(True)
    assert back==in0
    print("VERIFIED",cls.__name__,n,[(v['T'],v['Q'],v["ops"]["HMR"]) for v in [fw,bw]],flush=True)
    return fw,bw
def main():
    fast="--fast" in sys.argv
    x=samples(fast)
    fw,bw=execute(F3,x)
    if fast:return
    v=dict(scope="Exact F_3 only from 3 coefficients. Last 32 pairs are packed. 3 low moments and 687 packed bits idle.",
        weighted=102400,same_directed=40,additional_directed=len(x)-102440,rows=len(x),
        x_sha256=hashlib.sha256(x.tobytes()).hexdigest(),forward=fw,reverse=bw,
        T_both=fw["T"]+bw["T"],peak_Q=max(fw["Q"],bw["Q"]),
        weighted_HMR_coefficients=102400*(fw["ops"]["HMR"]+bw["ops"]["HMR"]),
        value_or_reset_errors=0,unpaid_HMR=0)
    (BASE/'receipts'/'three_factor.json').write_text(json.dumps({'VERIFIED':v},indent=2)+"\n",encoding='utf-8')
if __name__=="__main__":main()
