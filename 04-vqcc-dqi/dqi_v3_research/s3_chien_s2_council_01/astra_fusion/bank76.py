# SPDX-License-Identifier: Apache-2.0
"""Reduced replacement for #76 suffix jets 1..7. The caller supplies the seven dirty
words (x0,x1,x2,x3,e0,e1,H), preconditioned for the new join, plus native S,A,U,V.
No generator run. The two A products have simultaneous uses. See source76/NOTICE,
jet_macros.joint, converter.reverse_pair and r2_early.sequential for the source APIs.
"""
from functools import lru_cache

@lru_cache(None)
def rows(M,ds,j,derivative,shift):
    # Native X representation: t0 + t1*(X+shift).
    d=ds[j]
    l=1
    for i,di in enumerate(ds):
        if i!=j:l=M.mul(l,d^di)
    l0=M.inv(l);l1=M.div(l0,d^ds[0])
    x=(1,shift);y=(0,1)
    if derivative:
        h=M.sqrt(d)
        # theta_j=sqrt(X)=X+sqrt(delta_j).
        c=((h,M.mul(h,shift)^d),x,(1,shift^h^1),y)
    else:c=(x,(0,0),y,(0,0))
    return tuple(tuple(M.mul(scale,v) for v in u)
                 for scale,u in [*((l1,v) for v in c),*((l0,v) for v in c[1:])])

def fan(f,b,word,bank,j,derivative):
    assert len(bank)==7 and 1<=j<8
    ds=tuple(f['places'][i].d for i in range(8))
    shift=f['shift_to_native'](ds[j])
    for target,(a,c) in zip(bank,rows(f['M'],ds,j,derivative,shift),strict=True):
        if a:f['axpy'](b,word[:12],target,a)
        if c:f['axpy'](b,word[12:],target,c)

def product_fan(f,b,a,w,bank,j,derivative):
    ar=f['O'].A
    t=b.alloc_qubits(24)
    ar.product(b,a,w,t,2048)
    fan(f,b,t,bank,j,derivative)
    m=b.alloc_bits(24)
    b.hmr(t,m);b.free(t)
    f['phase_product'](b,a,w,m,ar.tensor24(2048));b.free(m)

def forward(f,b,s,a,u,v,bank,j):
    """Emit the two native 24-bit outputs and seven additive updates at 865+24."""
    assert b.num_allocated_qubits==865
    ar=f['O'].A
    t=b.alloc_qubits(24)
    ar.product(b,a,v,t,2048)
    fan(f,b,t,bank,j,True)
    b.cx(s,a);b.cx(u,v)
    ar.product(b,a,v,t,2048)
    b.cx(u,v);b.cx(s,a)
    b.swap(v,t)
    m=b.alloc_bits(24);b.hmr(t,m);b.free(t)
    rv=ar.make_record(b,m)
    product_fan(f,b,a,u,bank,j,False)
    ru=ar.emit_prefix(b,s,u,2048)
    b.cx(u,v)
    assert b.num_allocated_qubits==865
    return rv,ru

def backward(f,b,s,a,u,v,bank,j,recs,sequential=None):
    """Use the unmodified sequential closing. Only its explicit AU product gets a fanout.
    Calls within its _adjoint_consume, _inverse_norm and _consume_halves methods still use
    the original arithmetic. The filter also avoids intercepting the norm closing product.
    """
    if sequential is None:
        from r2_early import sequential
    assert b.num_allocated_qubits==865
    O=f['O']
    hits=[]
    class Ar:
        def __getattr__(self,key):return getattr(O.A,key)
        def product(self,builder,left,right,out,*rest,**kwargs):
            matched=(left is a and right is u and out is v)
            if matched:fan(f,b,v,bank,j,False)
            O.A.product(builder,left,right,out,*rest,**kwargs)
            if matched:
                fan(f,b,v,bank,j,False)
                hits.append(1)
    class Proxy:
        A=Ar()
        def __getattr__(self,key):return getattr(O,key)
    sequential(b,Proxy(),s,a,u,v)
    assert hits==[1]
    product_fan(f,b,a,v,bank,j,True)
    O.A.repay_product_input(b,u,recs[1])
    O.A.repay_product_input(b,v,recs[0])
    assert b.num_allocated_qubits==865
