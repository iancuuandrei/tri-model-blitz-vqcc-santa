# SPDX-License-Identifier: Apache-2.0
"""R40 S1 candidate. The Gate object is a local bit-sliced circuit surrogate.
No compiler, verifier, or driver from an earlier round runs here.
"""
from functools import cache
from isolated import Gates, F, ft, tw, s1, base, g24, wide, phase6, xor

def parity(w):return w.bit_count()&1

@cache
def trmask(k):
    if k==12:return sum(tw.sum_trace(1<<j,F)<<j for j in range(12))
    assert k==24
    return trmask(12)<<12

@cache
def dual_basis(k):
    mul=g24.mul24 if k==24 else F.mul
    gram=[sum(parity(mul(1<<i,1<<j)&trmask(k))<<i for i in range(k)) for j in range(k)]
    rows=ft.invert_binary_columns(gram)
    h=[ft.apply_linear(rows,1<<j) for j in range(k)]
    for j in range(k):
        for i in range(k):assert parity(mul(h[j],1<<i)&trmask(k))==int(i==j)
    return h

def classical_linear(mask,cols,width):
    result=[0]*width
    for bit,c in zip(mask,cols,strict=True):
        while c:
            j=c&-c
            result[j.bit_length()-1]^=bit.v
            c^=j
    return result

def lin(word,mask):
    v=0
    while mask:
        j=mask&-mask
        v^=word[j.bit_length()-1]
        mask^=j
    return v

def bitview(w):return tuple(q.v for q in w)

class Aggregate:
    """W=C + sum_i M_i T_i over K in trace-dual mask coordinates.
    All columns come from classically controlled binary linear maps.
    No extra quantum storage. Use the existing u-half pivots instead.
    """
    def __init__(self,pairs,constant,scalar):
        assert pairs
        self.entries=[]
        for t,m in pairs:
            mcoords=classical_linear(m,dual_basis(24),24)
            for i,v in enumerate(t):
                cols=[g24.mul24(1<<j,1<<i) for j in range(24)]
                coeffs=[0]*24
                for coeff,c in zip(mcoords,cols,strict=True):
                    while c:
                        j=c&-c
                        coeffs[j.bit_length()-1]^=coeff
                        c^=j
                self.entries.append((v,coeffs))
        self.constant=classical_linear(constant,dual_basis(24),24) if constant else [0]*24
        self.scalar=classical_linear(scalar,dual_basis(12),12) if scalar else [0]*12
    def add(self,q,mask):
        # Equivalent to X and CX with classical conditions, lane by lane.
        q.v^=lin(self.constant,mask)
        for t,col in self.entries:
            assert t!=q
            q.v^=lin(col,mask)&t.v
    def add_scalar(self,out):
        for q,s in zip(out,self.scalar,strict=True):q.v^=s

def outer(b,u,agg,N,Y,measured=None,drop=False):
    """XOR norm and relative numerator, or pay their measured dual product."""
    a,d=u[:12],u[12:]
    assert len(set(u+N+Y))==48
    for index,(L,R,Z) in enumerate(s1.tensor()):
        assert (L&4095) and (R&4095)
        p=ft.parity_pivot(b,a,L&4095)
        r=ft.parity_pivot(b,d,R&4095)
        agg.add(p,L>>12)
        agg.add(r,R&~4095)
        if measured is None:
            pivot=(Z&-Z).bit_length()-1
            targets=N+Y
            fan=[z for i,z in enumerate(targets) if i!=pivot and Z>>i&1]
            for z in fan:b.cx(targets[pivot],z)
            b.ccx(p,r,targets[pivot])
            for z in reversed(fan):b.cx(targets[pivot],z)
        elif index or not drop:
            for i,m in enumerate(measured):
                if Z>>i&1:b.ccz(m,p,r)
        agg.add(r,R&~4095)
        agg.add(p,L>>12)
        ft.parity_pivot(b,d,R&4095)
        ft.parity_pivot(b,a,L&4095)
    for part,cols in zip((a,d),tw.norm_columns(12,2048),strict=True):
        if measured is None:xor(b,part,N,cols)
        else:tw.phase_linear(b,part,measured[:12],cols)
    if measured is None:agg.add_scalar(Y)
    else:
        for i,m in enumerate(measured[12:]):b.phase^=m.v&agg.scalar[i]

def undo_relative(b,u,agg,Y):
    """Restore a dirty Y by two GF4096 products, using a single clean pivot."""
    q=b.alloc_qubits(1)[0]
    for part,shift in ((u[:12],12),(u[12:],0)):
        for l,r,z in tw.kernel(12):
            p=ft.parity_pivot(b,part,l)
            agg.add(q,r<<shift)
            j=(z&-z).bit_length()-1
            fan=[v for i,v in enumerate(Y) if i!=j and z>>i&1]
            for v in fan:b.cx(Y[j],v)
            b.ccx(p,q,Y[j])
            for v in reversed(fan):b.cx(Y[j],v)
            agg.add(q,r<<shift)
            ft.parity_pivot(b,part,l)
    b.free([q])
    agg.add_scalar(Y)

def measured_phase(b,u,pairs,constant=None,scalar=None,*,borrow=None,drop=False):
    agg=Aggregate(pairs,constant,scalar)
    N=b.alloc_qubits(12)
    Y=b.alloc_qubits(12) if borrow is None else borrow
    assert len(set(u+N+Y+[q for t,_ in pairs for q in t]))==48+24*len(pairs)
    outer(b,u,agg,N,Y)
    snapshot=bitview(N),bitview(Y)
    if borrow is None:
        wide.phase_inverse_trace_twelve(b,N,Y)
        assert snapshot==(bitview(N),bitview(Y))
        m=b.alloc_bits(24)
        b.hmr(N+Y,m)
        outer(b,u,agg,N,Y,m,drop)
        b.free(m);b.free(Y)
    else:
        mask=b.alloc_bits(12)
        b.put(mask,[trmask(12)]*b.N)
        phase6.phase(b,N,[(Y,mask,1)],None)
        assert snapshot==(bitview(N),bitview(Y))
        undo_relative(b,u,agg,Y)
        if not drop:phase6.phase(b,N,[(Y,mask,1)],None)
        b.free(mask)
        tw.erase_norm(b,u[:12],u[12:],N,2048)
    b.free(N)
    return snapshot

def split_12(x):return x&4095,x>>12
def reference(s,pairs,constant=0,scalar=0):
    v=g24.inverse24(s)
    norm=g24.mul24(v,v^(v>>12))
    assert norm<=4095
    sign=parity(constant&v)^parity(scalar&norm)
    for word,mask in pairs:sign^=parity(mask&g24.mul24(word,v))
    return sign

def check_tensor():
    terms=s1.tensor()
    assert len(terms)==99 and len(tw.kernel(12))==42
    for i in range(24):
        for j in range(24):
            a,c=split_12(1<<i);b,d=split_12(1<<j)
            assert ft.tensor_value(terms,1<<i,1<<j)==(F.mul(a,b)|((F.mul(a,d)^F.mul(b,c))<<12))
    assert all(l&4095 and r&4095 for l,r,_ in terms)
    return dict(dual_basis_pairs=24**2,dual_AND=len(terms),pivot_pairs=len(terms),trace_vectors_tested=24**2+12**2)

