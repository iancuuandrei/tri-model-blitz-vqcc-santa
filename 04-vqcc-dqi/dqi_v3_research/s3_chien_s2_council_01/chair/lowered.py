# SPDX-License-Identifier: Apache-2.0
"""Isolated gates at fwalk_unified (i=1,0) and native Hermite mask settlement.
There is no full generator or circuit serialisation here. Intentionally omit the standard
source_return, restore_divide_fused0 and sequential bodies, run those as separate contracts.
Product primitive equivalent to #76 _emit_bipartite_ccx, extended to a single classical control.
"""
from bridge1 import *
from functools import lru_cache

def ingress(f,b,r1,h1,frame,ga,H):
    """Call in polynomial coordinates BEFORE native_place at the i=1 source_return.
    The two returned masks use the native 2048 basis expected by reverse_pair_fused0."""
    r0,q0,h0,d=frame
    assert d==d0 and b.num_allocated_qubits==865
    r,q,a=map(flat,(r1,q0,r0))
    h=list(map(flat,h1));p=list(map(flat,h0))
    theta=lambda x:cp(x,root)
    axpy(b,h[1],h[0],theta)
    owed=[]
    for j in (1,0):
        tmp=b.alloc_qubits(24)
        prod(b,r,h[j],tmp,tensor24(d1))
        scale(b,h[j],sep)
        prod(b,q,tmp,h[j]+p[j]+(p[0] if j else []),QODD if j else QEVEN)
        scale(b,tmp,sep)
        prod(b,a,h[j],tmp,tensor24(d1))
        if j:axpy(b,tmp[12:],H,lambda w:M.mul(w,top_trace))
        else:axpy(b,tmp,h[1],lambda w:w)
        for k in (0,12):prod(b,ga,tmp[k:k+12],h[j][k:k+12],base)
        axpy(b,tmp,h[j],theta)
        # Match the ORIGINAL i=0 mask convention, now for the second place.
        native_change(b,tmp,d1)
        m=b.alloc_bits(24)
        b.hmr(tmp,m);b.free(tmp)
        owed.append(m)
    axpy(b,h[1],h[0],theta)
    return tuple(owed)

def flat(p):return [v for part in p for v in part]
def parity(b,w,m):
    i,*js=bits(m)
    for j in js:b.cx(w[j],w[i])
    return w[i]
def prod(b,x,y,out,t,phase=False):
    for l,r,k in t:
        if not k:continue
        u,v=parity(b,x,l),parity(b,y,r)
        if phase:
            for j in bits(k):b.ccz(out[j],u,v)
        else:
            i,*js=bits(k)
            for j in js:b.cx(out[i],out[j])
            b.ccx(u,v,out[i])
            for j in js:b.cx(out[i],out[j])
        parity(b,y,r);parity(b,x,l)
def axpy(b,x,y,fn):
    for i,src in enumerate(x):
        for j in bits(fn(1<<i)):b.cx(src,y[j])
@cache
def net(cols):
    # Binary Gauss-Jordan. All swaps expanded, no clean bit hidden in a wire permutation.
    rows=source_forms(cols,len(cols));ops=[]
    def add(i,j):
        rows[j]^=rows[i];ops.append((i,j))
    for j in range(len(rows)):
        if not rows[j]>>j&1:
            i=next(i for i in range(j+1,len(rows)) if rows[i]>>j&1)
            add(i,j)
        for i in range(len(rows)):
            if i!=j and rows[i]>>j&1:add(j,i)
    assert rows==[1<<i for i in range(len(rows))]
    return tuple(reversed(ops))
def scale(b,x,c):
    assert len(x)%12==0
    for start in range(0,len(x),12):
        for i,j in net(tuple(M.mul(1<<i,c) for i in range(12))):
            b.cx(x[start+i],x[start+j])
def native_change(b,t,d):
    k=shift(d)
    axpy(b,t[12:],t[:12],lambda x:M.mul(x,k))
@cache
def shift(d):return next(x for x in range(4096) if M.mul(x,x)^x==d^2048)
def remcols(d,n):
    return transpose([(M.pmod([0]*j+[1],[d,1,1])+[0,0])[:2] for j in range(n)])
@cache
def setup():
    pts=GEN['gf16_subfield_embedding']()[2]
    cc=remcols(d0,16)+[powers(p,M.mul,16) for p in pts[:14]]
    rows=sum([remcols(d,16) for d in ds[2:]],[])
    L,R=plan()
    # The 13th term is a linear form, evaluated with a pivot on occupied words.
    left=mat(mat(L,rows),inverse(cc))
    assert mat(left,cc)==mat(L,rows)
    return cc,left,R

def hold(b,words,co):
    i=next(i for i,x in enumerate(co) if x)
    w=words[i];k=co[i]
    def pick():
        for j,x in enumerate(co):
            if j!=i and x:
                fac=M.div(x,k)
                axpy(b,words[j],w,lambda t:M.mul(t,fac))
    pick()
    if k!=1:scale(b,w,k)
    def cancel():
        if k!=1:scale(b,w,M.inv(k))
        pick()
    return w,cancel

def short_cross(b,c,q,Y):
    """Replace only the forward direct_cross(i=0). C is already in its cc chart.
    Keep slots 1,7+tail boundary and both operands intact. Never read or overwrite slot 1."""
    cc,L,R=setup()
    assert len(c)==16 and len(Y)==2 and len(Y[0])==17
    for row in Y:
        h=flat(row[:2]);scale(b,h,tab[0]['R0'])
        def apply(operand,pay=False):
            for j,(l,r) in enumerate(zip(L,R,strict=True)):
                x,undo=hold(b,c,l)
                y,revert=hold(b,row[4:16],r)
                coeff=tuple((u,v,(w^(M.mul(j,w)<<12)) if j<12 else w<<12) for u,v,w in base)
                prod(b,x,y,operand,coeff,pay)
                revert();undo()
        tmp=b.alloc_qubits(24)
        apply(tmp)
        prod(b,flat(q),tmp,h,tensor24(d0))
        m=b.alloc_bits(24)
        b.hmr(tmp,m);b.free(tmp)
        apply(m,True)
        b.free(m)

def native_repay(b,a,red,odd,owed):
    """Same phase as reverse_pair_fused0, AFTER its unmodified sequential call."""
    for x,m in zip((odd,red),owed,strict=True):
        prod(b,a,x,m,tensor24(2048),True)
        b.free(m)

# Real wire ordering of the source after accounting for the 13 outside qubits.
def word(i):return list(range(13+12*i,25+12*i))
A=[word(i) for i in range(1,36,2)]
B=[word(i) for i in range(0,36,2)]
Y=[[word(i) for i in range(36+j,70,2)] for j in (0,1)]
H=word(70)
assert sorted(flat(A+B+Y[0]+Y[1]+[H]))==list(range(13,865))
C=A[2:];ga=B[-1]
h0=[r[:2] for r in Y];h1=[r[2:4] for r in Y]

class Bits:
    """Builder with integer handles and packed bit planes. Every CX, CCX and CZ is executed.
    Each HMR result is a separate formal variable, whose coefficient must vanish before free."""
    def __init__(self):
        self.v=[0]*889;self.num_allocated_qubits=865;self.peak=865
        self.due={};self.hist=collections.Counter();self.issued=0;self.peak_cl=0
        self.measured=[];self.touched=set()
    def alloc_qubits(self,n):
        assert self.num_allocated_qubits==865 and n==24
        self.num_allocated_qubits+=n;self.peak=max(self.peak,self.num_allocated_qubits)
        assert not any(self.v[865:])
        return list(range(865,889))
    def alloc_bits(self,n):
        r=list(range(1000+self.issued,1000+self.issued+n));self.issued+=n
        self.due.update({j:0 for j in r});self.peak_cl=max(self.peak_cl,len(self.due))
        return r
    def free(self,w):
        if w[0]>=1000:
            for i in w:assert self.due.pop(i)==0
        else:
            assert self.num_allocated_qubits==889 and w==list(range(865,889))
            assert not any(self.v[865:]);self.num_allocated_qubits-=24
    def hmr(self,r,m):
        assert len(r)==len(m)==24
        for i,j in zip(r,m):
            self.measured.append(self.v[i]);self.due[j]^=self.v[i];self.v[i]=0
        self.hist['HMR']+=24
    def ccx(self,i,j,k):
        assert i!=j and i!=k and j!=k and min(i,j,k)>=13 and max(i,j,k)<self.num_allocated_qubits
        self.v[k]^=self.v[i]&self.v[j]
        self.hist['CCX']+=1
    def ccz(self,m,i,j):
        assert m in self.due and i!=j and min(i,j)>=13 and max(i,j)<self.num_allocated_qubits
        self.due[m]^=self.v[i]&self.v[j]
        self.hist['classically_controlled_CZ']+=1
    def cx(self,i,j):
        assert i!=j and 13<=i<self.num_allocated_qubits and 13<=j<self.num_allocated_qubits
        self.v[j]^=self.v[i]
        self.hist['CX']+=1
    def bind(self,x,values):
        for i,v in zip(x,values,strict=True):self.v[i]=v
    def get(self,x):return [self.v[i] for i in x]
    def others(self,x):
        z=set(x);return [u for j,u in enumerate(self.v) if j not in z]
