# SPDX-License-Identifier: Apache-2.0
"""A reversible projected-weight operator on the N,D register. Multiplication and division
by X^8+X+c modulo D, where the image of X^8+X omits c. No support input or hidden wires.
Uses R4 field gates and R5 transposed interpolation, checked on bit planes.
"""
from common import *
sys.path.insert(0,str(R5/'chair'))
from triangular import Fused,apply,middle
from retain import N,T,Z,W,H,power
from boolean import bits,trace
from functools import lru_cache
from collections import Counter
import struct
def sq(x):return mul(x,x)
def line(a):return a^sq(a)^sq(sq(a))
B=next(x for x in range(1,4096) if trace(x))
C0=line(B)
ROOTS=[x for x in range(4096) if line(x)==C0]
def weight(x):return power(int(x),8)^int(x)^C0
assert len(ROOTS)==4 and all(trace(b) for b in ROOTS)
assert len({weight(x) for x in range(4096)})==512 and all(weight(x) for x in range(4096))
@lru_cache(None)
def remainder(b):
    # X^i mod X²+X+b
    v=[(1,0)]
    for _ in range(35):
        x,y=v[-1];v.append((mul(y,b),x^y))
    return v
def binary(rows):
    a=rows.copy();n=len(a);program=[]
    def add(i,j):
        a[j]^=a[i];program.append((i,j))
    for j in range(n):
        if not (a[j]>>j)&1:add(next(k for k in range(j+1,n) if a[k]>>j&1),j)
        for k in range(n):
            if k!=j and a[k]>>j&1:add(j,k)
    assert a==[1<<i for i in range(n)]
    plan=program[::-1]
    test=[1<<i for i in range(n)]
    for i,j in plan:test[j]^=test[i]
    assert test==rows
    return plan
@lru_cache(None)
def crt():
    rows=[0]*96
    for b0,b in enumerate(ROOTS):
        for j,(u,v) in enumerate(remainder(b)[:8]):
            for h,y in enumerate((u,v)):
                for l in range(12):
                    for z in bits(mul(y,1<<l)):rows[24*b0+12*h+z]^=1<<(12*j+l)
    return binary(rows)
@lru_cache(None)
def lift(b):
    # t -> t+b*t^2 has kernel {0, 1/b}. Its range is Tr(b*z)=0.
    # Record one separating bit, and choose a public last column outside the range.
    ker=power(b,4094)
    cut=bits(ker)[0]
    extra=mul(ker,B)
    rows=[0]*13
    for i in range(12):
        y=(1<<i)^mul(b,sq(1<<i))
        for j in bits(y):rows[j]^=1<<i
    rows[12]=1<<cut
    for j in bits(extra):rows[j]^=1<<12
    assert trace(mul(b,extra))==1
    return binary(rows)
def price(ops):return sum(ops[k] for k in ('CCX','CCZ','CSWAP'))
class Machine(Fused):
    def __init__(self,data,n):
        super().__init__(data,n,35)
        self.boundary=840;self.shots=n;self.paid=0
        self.last=Counter();self.sections={}
    def mark(self,label):
        assert self.pending is None and len(self.free)==36 and not any(self.v[t] for t in self.free)
        o=self.o-self.last;self.last=self.o.copy()
        self.sections[label]=dict(T=price(o),HMR=o['HMR'],ops=dict(o))
    def finish_measure(self):
        super().finish_measure();self.paid+=self.shots
    def compact_scale(self,d,targets,divide):
        # Discard and regenerate the 6-bit norm. Peak 30 clean wires rather than 36.
        def norm():return self.form(N,d,6)
        def low(n):
            t=self.form(T,n,3)
            return t,self.form(Z,t,3)
        def undo(n,t,z):
            self.form(Z,t,3,z);self.form(T,n,3,t)
        m=norm()
        t,z=low(m);w=self.form(W,m+z,6)
        undo(m,t,z);h=self.form(H,d+w,12)
        self.form(N,d,6,m)
        nonzero=0
        for i in d:nonzero|=self.v[i]
        assert nonzero==self.one
        for a in targets:
            p,q=(h,d) if divide else (d,h)
            tmp=self.product(p,0,a,0)
            self.swap(a,tmp)
            self.product(q,0,a,0,erase=tmp)
        m=norm()
        self.form(H,d+w,12,h)
        t,z=low(m);self.form(W,m+z,6,w)
        undo(m,t,z);self.form(N,d,6,m)
    def quadratic(self,c,d,x,y,b,rev):
        # c+d*tau, tau²=tau+b. If c=0, conjugate both operands and then the output.
        flag=self.alloc();self.zero_xor(c,flag)
        self.add(d,c,flag);self.add(y,x,flag)
        # t=d/c. Apply an upper shear, determinant, lower shear and simultaneous scale.
        def upper():self.distribute(d,y,[x],[b])
        def lower():self.product(d,0,x,0,target=y)
        if rev:self.compact_scale(c,[x,y,d],True);lower()
        else:self.compact_scale(c,[d],True);upper()
        extra=self.alloc()
        plan=lift(b)
        self.linear(d+[extra],plan);self.x(d[0])
        self.compact_scale(d,[y],rev)
        self.x(d[0]);self.linear(d+[extra],plan,True)
        self.release(extra)
        if rev:upper();self.compact_scale(c,[d],False)
        else:lower();self.compact_scale(c,[x,y,d],False)
        self.add(y,x,flag);self.add(d,c,flag)
        self.zero_xor(c,flag);self.release(flag)
    def quotient(self,hi,d,rev):
        # Upper eight terms of M*N and upper unit triangular multiplication by D.
        if not rev:self.add(hi[-1],hi[0])
        apply(self,hi[::-1],d[::-1],not rev)
        if rev:self.add(hi[-1],hi[0])
        self.mark("quotient")
    def addterm(self,d,j,idx,c):
        if idx<35:self.cxmul(d[idx],d[j],c)
        elif idx==35:
            for t in bits(c):self.x(d[j][t])
    def middle(self,lo,hi,d):
        # In d[j] obtain [X^(j-8)] D/M at infinity. D[35] is implicit.
        for order in (range(34,0,-1),range(1,35)):
            for j in order:
                self.addterm(d,j,j+7,1);self.addterm(d,j,j+8,C0)
            if order.step<0:middle(self,hi,lo,d[1:])
        self.mark("middle")
    def evaluate(self,d,b):
        for i,(l,h) in enumerate(remainder(b)):
            if i>=2:
                self.addterm(d,0,i,l);self.addterm(d,1,i,h)
    def residues(self,hi,d,rev):
        w=sum(hi,[])
        self.linear(w,crt())
        for j,b in enumerate(ROOTS):
            self.evaluate(d,b)
            self.quadratic(d[0],d[1],hi[2*j],hi[2*j+1],b,rev)
            self.evaluate(d,b)
        self.linear(w,crt(),True)
        self.mark("quadratic_residues")
    def join(self,v,rev):
        for i in (range(26,-1,-1) if rev else range(27)):
            self.add(v[8+i],v[1+i]);self.cxmul(v[8+i],v[i],C0)
        self.mark("combine")
    def run(self,rev):
        v=self.words[:35];d=self.words[35:]
        if not rev:
            lo,hi=v[:27],v[27:]
            self.quotient(hi,d,False);self.middle(lo,hi,d);self.residues(hi,d,False)
            v=hi+lo;self.join(v,False)
        else:
            self.join(v,True);hi,lo=v[:8],v[8:]
            self.residues(hi,d,True);self.middle(lo,hi,d);self.quotient(hi,d,True)
            v=lo+hi
        out,bill=self.finish(v+d)
        assert self.paid==bill['ops']['HMR']*self.shots
        assert bill['Q']==872 and bill['T']==sum(x['T'] for x in self.sections.values())
        assert self.sections['quotient']['T']==17*42 and self.sections['middle']['T']==34*42
        return out,dict(**bill,segments=self.sections,unpaid_HMR=0,HMR_lanes_checked=self.paid)
def parent(x):
    lib=dll("project_unit")
    f=np.empty_like(x);g=np.empty_like(x);stats=np.zeros(16,np.int64)
    for i in range(0,len(x),8192):
        sl=slice(i,i+8192)
        call(lib.reference,x[sl],f[sl],g[sl],stats)
    return f,g,stats
def main():
    fast="--fast" in sys.argv
    x=inp(fast)
    if fast:x=x[:118]
    n=len(x);f,g,stats=parent(x)
    print("VERIFIED M",C0,ROOTS,"samples",n,flush=True)
    hf,hg=sha(f),sha(g)
    if not fast:assert hf==load(R6/'receipts'/'mask.json')['sha_parent']
    a,b=pack(f),pack(g);del f,g
    val,down=Machine(a,n).run(False)
    assert val==b
    print("VERIFIED projected weight",down['Q'],down['T'],[(s,v['T']) for s,v in down['segments'].items()],flush=True)
    orig,up=Machine(val,n).run(True)
    assert orig==a
    print("VERIFIED projected inverse",up['Q'],up['T'],stats.tolist(),flush=True)
    if fast:return
    write('unit',dict(VERIFIED=dict(scope="Exact N -> (X^8+X+c)N mod D and inverse. One such multiply does not split a group or construct H.",
        weighted=102400,directed=n-102400,sha_input=hf,sha_output=hg,c=C0,quadratic_constants=ROOTS,
        forward=down,inverse=up,T_both=down['T']+up['T'],pivot_counts=stats.tolist(),errors=0,restoration_errors=0,unpaid_HMR=0,
        peak_RSS_bytes=peak())))
if __name__=="__main__":main()
