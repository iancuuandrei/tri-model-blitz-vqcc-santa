# SPDX-License-Identifier: Apache-2.0
"""Compact midpoint-reflection compiler. See NOTICE for credits."""
from rev import Circuit,Emit,idx,bits,bitvec
from build import root,bm,route,local
from pathlib import Path
from functools import lru_cache
import math,json,sys
from decimal import Decimal,localcontext

def record(c,label,**items):
    def describe(v):
        if type(v) is list:return [('1' if x==1 else f'q{idx(x)}') for x in v]
        return v
    c.events.append(dict(label=label,layer=len(c.layers),free=len(c.free),**{k:describe(v) for k,v in items.items()}))

def butterfly():
    # A shift of k on 11 base-four digits padded with k high zero digits.
    # At bit j the higher digit of k is toggled by carry from lower digits.
    work=[list(range(11-k))+[None]*k for k in range(11)]
    for j in range(4):
        step=1<<j
        for p in range(11-step):
            if p&step:continue
            u=p+step
            flags=[(k>>j&1)^int(k%step>p%step) for k in range(11)]
            use=False
            for k,row in enumerate(work):
                if flags[k]:
                    if row[p]!=None or row[u]!=None:use=True
                    row[p],row[u]=row[u],row[p]
            if use:yield p,u,[i for i in range(1,11) if flags[i]!=flags[i-1]]
    assert all(row==[None]*k+list(range(11-k)) for k,row in enumerate(work))

def norm(c):
    c.mark='normalize'
    P=[None]+c.take(10)
    X=c.x
    # The high pair 11 is excluded by XMAX.
    c.xor(X[20]^X[21]^1,P[1])
    for i in range(2,11):c.multi_and([P[i-1],1^X[23-2*i],1^X[22-2*i]],P[i])
    for a,b,sel in butterfly():
        wire=P[sel[0]]
        fan=sum(P[j] for j in sel[1:])
        c.xor(fan,wire)
        for t in (0,1):c.swap(wire,X[2*a+t],X[2*b+t])
        c.xor(fan,wire)
    record(c,'shifted',thermometer=P[1:],n=X)
    K=[P[1<<i] for i in range(4)]
    for i in range(3):c.xor(sum(P[t] for t in range(2<<i,11,1<<i)),K[i])
    # Peel six redundant thermometer flags, then rebuild in reverse order.
    a,b,d,e=K
    c.xor(e,P[6])
    c.xor(d^e,P[3])
    c.xor(e^P[6],P[5])
    c.xor(e,P[7])
    left=[]
    for p,u,v in [(10,e,b),(9,e,a^b),(7,P[6],a),(5,d^P[6],a),(3,b^P[6],a),(6,b,d)]:
        f,r=c.layer()
        f.cz(u,v,c.hmr(f,P[p]))
        r.ccx(u,v,P[p])
        left.append(P[p])
    c.drop(sorted(left))
    record(c,'normalized',K=K,n=X)
    return K

@lru_cache(None)
def plan(n,s):
    # Minimize unconditional products plus half the products in an HMR replay.
    if n<=s:return (0,n)
    if s<2:return (1000000,0)
    return min((j-1+plan(n-j,s-1)[0],j) for j in range(1,s+1))

class Compact(Circuit):
    def __init__(self,Q):
        super().__init__(Q,smart=True)
        self.events=[]
        self.rows=[]
    def add(self,A,B,cin=0,neg=0):
        assert len(A)==len(B)
        while B and A[0]==cin==0:A=A[1:];B=B[1:]
        if not B:return
        assert all(not x&sum(B) for x in A+[cin,neg])
        if A[0]==1 and cin==0:
            # The first carry is an affine function of the new bottom sum.
            self.xor(1,B[0])
            self.add(A[1:],B[1:],B[0]^neg^1,neg)
            return
        f,r=self.layer()
        n=len(B)-2
        if n<0:
            f.cx(A[0]^cin,B[0]);r.cx(A[0]^cin,B[0]);return
        pool=self.take(min(n,len(self.free)))
        s=len(pool)
        assert s>=min(n,2),(self.mark,n,s)
        m=[None]*(n+1)
        carry=cin
        for i in range(n):
            t=pool[i%s]
            f.maj(A[i],B[i]^neg,carry,t)
            f.cx(A[i]^carry,B[i])
            if i:m[i]=self.hmr(f,carry)
            carry=t
        f.maj(A[n],B[n]^neg,carry,B[n+1]);f.cx(A[n+1],B[n+1])
        f.cx(A[n]^carry,B[n])
        if n:m[n]=self.hmr(f,carry)
        # Standard recursion for clean groups. When limited by scratch,
        # low Cuccaro cells can borrow the operand between their MAJ and inverse.
        def clean(i,c,free):
            if i==n:
                r.cx(A[n]^c,B[n])
                r.cx(A[n+1],B[n+1]);r.maj(A[n],B[n]^neg,c,B[n+1])
                return
            price,j=plan(n-i,len(free))
            assert price<1000000
            C=[c]+free[:j]
            def release(k):
                mm=self.hmr(r,C[k+1])
                r.repair(A[i+k],B[i+k]^neg,C[k],mm)
            for k in range(j):
                z=i+k
                r.cx(A[z]^C[k],B[z])
                r.maj(A[z],B[z]^neg,C[k],C[k+1])
                r.z(C[k+1],m[z+1])
            if n>i+j:
                for k in reversed(range(j-1)):release(k)
                clean(i+j,C[j],free[:j-1]+free[j:])
                check=self.hmr(r,C[j])
                r.gate('PUSH_CONDITION',m=check)
                for k in range(j-1):r.maj(A[i+k],B[i+k]^neg,C[k],C[k+1])
                r.repair(A[i+j-1],B[i+j-1]^neg,C[j-1],check)
                for k in reversed(range(j-1)):release(k)
                r.gate('POP_CONDITION')
            else:
                clean(i+j,C[j],[])
                for k in reversed(range(j)):release(k)
        def can_borrow(i):
            t=A[i]&~1
            return t>0 and t.bit_count()==1 and not (neg|cin)&t and not any(a&t for a in A[i+1:]) and not any(a&t for a in A[:i])
        # A carry can also be held on the current B cell, borrowing a 
        # previous reconstructed operand. A constant first cell uses one
        # clean wire. For non-borrowable spans fall back to a clean prefix.
        def prefix(i,c,free):
            if plan(n-i,len(free))[0]<1000000:return clean(i,c,free)
            if not getattr(self,"narrow",False) and can_borrow(i) and c>1 and c.bit_count()==1:
                a=A[i]&~1
                b=B[i]
                r.cx(A[i]&1,a)
                r.cx(c^neg,b)
                r.cx(a,c)
                r.ccx(b,c,a)
                r.z(a,m[i+1])
                prefix(i+1,a,free)
                r.ccx(b,c,a)
                r.cx(a,c)
                r.cx(a^neg,b)
                r.cx(A[i]&1,a)
                return
            # Recompute after the high part on demand, using a measured
            # checkpoint at the last clean slot. Can cover a constant span.
            if len(free)>=2 and not getattr(self,"narrow",False):
                rem=n-i
                # Choose a block, possibly walking the entirety of a constant
                # word with two reusable carries before a direct replay.
                if all(can_borrow(t) for t in range(i+1,n-min(1,len(free)-1))):
                    length=1
                elif len(free)>=3 and any(can_borrow(t) for t in range(i+1,n)):
                    length=next(t-i for t in range(i+1,n) if can_borrow(t))
                else:length=rem
                if length<=len(free) and (len(free)>2 or length==1):
                    C=[c]+free[:length]
                    for k in range(length):
                        z=i+k
                        r.cx(A[z]^C[k],B[z])
                        r.maj(A[z],B[z]^neg,C[k],C[k+1])
                        r.z(C[k+1],m[z+1])
                    def release(k):
                        mm=self.hmr(r,C[k+1]);r.repair(A[i+k],B[i+k]^neg,C[k],mm)
                    for k in reversed(range(length-1)):release(k)
                    prefix(i+length,C[-1],free[:length-1]+free[length:])
                    if length==1:release(0)
                    else:
                        check=self.hmr(r,C[-1])
                        r.gate('PUSH_CONDITION',m=check)
                        for k in range(length-1):r.maj(A[i+k],B[i+k]^neg,C[k],C[k+1])
                        r.repair(A[i+length-1],B[i+length-1]^neg,C[-2],check)
                        for k in reversed(range(length-1)):release(k)
                        r.gate('POP_CONDITION')
                    return
            # General no-borrow fallback, unconditionally reconstructing
            # prefixes while repaying independent signs. No nested PUSH.
            assert len(free)>=2,(self.mark,i,n,len(free))
            pending=[None]*(n-i)
            for k in range(n-i,0,-1):
                prev=c
                for j in range(k):
                    z=i+j
                    t=free[j%2]
                    if k==n-i:r.cx(A[z]^prev,B[z])
                    r.maj(A[z],B[z]^neg,prev,t)
                    r.z(t,m[z+1] if k==n-i else pending[j])
                    if j:pending[j-1]=self.hmr(r,prev)
                    prev=t
                if k==n-i:clean(n,prev,[])
                else:r.repair(A[i+k],B[i+k]^neg,prev,pending[k])
                pending[k-1]=self.hmr(r,prev)
            r.repair(A[i],B[i]^neg,c,pending[0])
        # Extra qubits which are free only on the reverse sweep.
        rev=pool+getattr(self,"extra",[])
        solo=cin & ~1 & ~neg
        for a in A:solo&=~a
        if plan(n,len(rev))[0]>=1000000 and solo:
            p=solo&-solo
            r.cx(cin^p,p)
            prefix(0,p,rev)
            r.cx(cin^p,p)
        else:
            prefix(0,cin,rev)
        self.rows.append(dict(stage=self.mark,target=[idx(b) for b in B],carry_pool=[idx(t) for t in pool],undo_extra=[idx(t) for t in rev if t not in pool],layer=len(self.layers)-1))
        self.drop(pool)

def simple_fit(name):
    fit=json.loads(Path(name).read_text())
    assert fit['margin']>0 and fit['failed']==0
    return fit

def angles(aa):
    with localcontext() as ctx:
        ctx.prec=100
        out=[]
        for i,a in enumerate(aa):
            s=format(Decimal(a)/Decimal(1<<63),'f')
            out.append(f'{i} '+(s if '.' in s else s+'.0'))
        return '\n'.join(out)+'\n'




