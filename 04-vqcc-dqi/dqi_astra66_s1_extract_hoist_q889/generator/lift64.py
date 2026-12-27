# SPDX-License-Identifier: Apache-2.0
"""Stream a transformed GF(4) place through the child GF(64) reciprocal.
With 13 free qubits this cuts the surrounding GF(4096) inverse to 63.
"""
from functools import cache
import kickmix as km
from tower_inverse import quadratic_basis,apply_inplace_linear as change,norm_columns,rows_from_columns,erase_norm
from neon_kernels import emit_mixed_terms,gf64_lift_data,_complete_invertible_basis
from quantum_reciprocal import xor_linear
from kernel19 import narrow19 as inverse20

@cache
def plan():
    rows=gf64_lift_data()['norm_terms_r']
    # Select the place with the lowest CNOT cost on the two scale registers.
    j=min(range(5),key=lambda j:sum((t[2]&63).bit_count() for t in rows[3*j:3*j+3]))
    a,b,c=[x for x,y,z in rows[3*j:3*j+3]]
    t,u,v=[z&63 for x,y,z in rows[3*j:3*j+3]]
    assert a^b==c and u^v==t
    d,e,f=a<<6,b<<6,c<<6
    # Xi = A0(B0+A1), A1(B1+A0), A2(B2+A0).
    # m0 = X0+X1, m1 = X1+X2+A0, r = X0+X1+X2+A1.
    norm=[(a,d^b,t^64),(b,e^a,u^64),(c,f^a,v^64)]
    # At this place the local chart is (A, alpha*A+B) over GF(4).
    p,q=b<<12,a<<12
    first=[(p^b^e,q^c^f,v),(p^a^d,q^b^e,u)]
    p,q=b<<6,a<<6
    second=[(p^c,q^a,t<<6),(p^b,q^c,v^(u<<6)),(p^a,q^b,u^(v<<6))]
    for i,(l,r,z) in enumerate(rows):
        if i//3!=j:
            norm.append((l,r,z&63))
            first.append((l,r<<6,z&63))
            second.append((l,r,(z&63)<<6))
    nc=[(v if a>>i&1 else 0)^(64 if b>>i&1 else 0) for i in range(6)]
    lc=[(t if a>>i&1 else 0)^(u if b>>i&1 else 0) for i in range(6)]
    return norm,first,second,nc,lc,rows_from_columns(_complete_invertible_basis([t],6)),j
def inverse12(b,x,*,keep_child=False):
    info=quadratic_basis(12);change(b,x,info['to_tower'])
    A,B=x[:6],x[6:]
    mem=b.alloc_qubits(7)
    w=mem[:6]
    norm,first,second,nc,lc,rows,j=plan()
    for word,cols in zip((A,B),norm_columns(6,info['delta'])):xor_linear(b,word,w,cols)
    xor_linear(b,A,mem,nc)
    emit_mixed_terms(b,x,mem,norm)
    masks=inverse20(b,w)
    import nested_norm_inverse as nn
    nn.repay_norm_entry(b,A,B,info['delta'],masks)
    tmp=km.array([mem[6],*b.alloc_qubits(5)])
    change(b,tmp,rows)
    xor_linear(b,A,tmp,lc)
    emit_mixed_terms(b,km.array([*x,*w]),tmp,first)
    b.swap(A,tmp)
    ma=b.alloc_bits(6);b.hmr(tmp,ma)
    xor_linear(b,B,tmp,lc)
    emit_mixed_terms(b,km.array([*B,*w]),km.array([*A,*tmp]),second)
    b.swap(B,tmp)
    mb=b.alloc_bits(6);b.hmr(tmp,mb);b.free(tmp)
    b.cx(B,A)
    # S1 #66, 2026-12-27. The 25-helper chart can retain the child
    # until its measured parent has been repaid against the rebuilt norm.
    if not keep_child:
        erase_norm(b,A,B,w,info['delta']);b.free(w)
    change(b,x,info['from_tower'])
    return ((ma,mb),w) if keep_child else (ma,mb)