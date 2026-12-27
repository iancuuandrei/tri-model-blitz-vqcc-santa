# SPDX-License-Identifier: Apache-2.0
"""A 17-AND inverse over GF(64). Field arithmetic uses six norm products,
three GF(8) inversion gates, then eight shared products in the truth-table
quotient. The output fits in 13 added qubits including the returned six.
"""
from functools import cache
import kickmix as km
from field_tensor import parity_pivot
from tower_inverse import apply_inplace_linear,erase_norm
from quantum_reciprocal import xor_linear
from neon_kernels import emit_mixed_terms
from inverse19 import geometry,parity
from half_search import lin,rref,rowrep

# Gates in coordinates (x_lo, x_hi, w, raw). w=norm(x)^-1.
LINEAR=(21568,30486,7455,14944,6256,24908)
GATES=((32,25437,9),(2353,17279,7),(2842,29730,2),(3283,14303,6),
       (4042,21809,63),(4092,12567,24),(10521,18459,27),(15031,21205,45))
ORDER=(0,4,6,7,5,1,2,3)

def coeff(rows,t):
    result=rowrep(t,rows)
    assert result is not None
    return result[0]

@cache
def schedule():
    # Coordinates are independent formal variables, including all products.
    # Retain exactly the row space required by future controls and partial outputs.
    fixed=tuple(1<<j for j in range(9))
    live=tuple(1<<j for j in range(15))
    out=list(LINEAR)
    prev=[]
    steps=[]
    for i,idx in enumerate(ORDER):
        a,b,v=GATES[idx]
        L,R=coeff(live,a),coeff(live,b)
        assert not any(t>>15 for j,t in enumerate(live) if (L|R)>>j&1)
        new=1<<(15+i)
        z=rowrep(v,prev)
        if z is None:
            mask=1<<len(live)
            mid=live+(new,)
        else:
            # A dependent output direction is XORed directly into the right
            # partial outputs. Never measure a nonlinear final-layer product.
            mask=sum(parity(z[0]&(w>>15))<<j for j,w in enumerate(live))
            mid=tuple(w^(new if (mask>>j)&1 else 0) for j,w in enumerate(live))
        assert not ((L|R)&mask) and mask and len(mid)<=19
        prev.append(v)
        for j in range(6):
            if (v>>j)&1:out[j]^=new
        needs=[z for t in ORDER[i+1:] for z in GATES[t][:2]]
        nxt=rref([*fixed,*needs,*out]) if needs else (*fixed,*out)
        assert tuple(nxt[:9])==fixed
        full=list(nxt)
        for t in mid:
            if t>>15==0 and rowrep(t,full) is None:full.append(t)
        assert len(full)==len(mid)==len(rref(full))
        mat=tuple(coeff(mid,t) for t in full)
        discard=tuple(t>>9 for t in full[len(nxt):])
        assert all(w&511==0 and 0<w>>9<64 for w in full[len(nxt):])
        steps.append(((L,R,mask),mat,discard))
        live=tuple(nxt)
    assert len(live)==15
    return tuple(steps)

def fresh17(b,x,keep_w=False):
    import nested_norm_inverse as nni
    to,fr,raw,ncols,_,_,_,_,k=geometry()
    assert k==5 and list(raw)==[(6,5),(2,4),(7,6),(1,3),(4,1),(5,2)]
    apply_inplace_linear(b,x,to)
    p=b.alloc_qubits(6)
    emit_mixed_terms(b,x,p,[(l,r<<3,1<<i) for i,(l,r) in enumerate(raw)])
    w=b.alloc_qubits(3)
    xor_linear(b,km.array([*x,*p]),w,ncols)
    nni.inverse_three(b,w)
    spare=b.alloc_qubits(4)
    q=km.array([*x,*w,*p,*spare])
    for gate,mat,discard in schedule():
        emit_mixed_terms(b,q,q,[gate])
        apply_inplace_linear(b,q[:len(mat)],mat)
        if discard:
            ms=b.alloc_bits(len(discard))
            b.hmr(q[len(mat)-len(discard):len(mat)],ms)
            for i,(l,r) in enumerate(raw):
                a=parity_pivot(b,x[:3],l)
                c=parity_pivot(b,x[3:],r)
                for j,u in enumerate(discard):
                    if u>>i&1:b.ccz(ms[j],a,c)
                parity_pivot(b,x[3:],r)
                parity_pivot(b,x[:3],l)
            b.free(ms)
    b.free(spare)
    if not keep_w:
        erase_norm(b,p[:3],p[3:],w,k)
        b.free(w)
    apply_inplace_linear(b,p,fr)
    apply_inplace_linear(b,x,fr)
    return (p,w) if keep_w else p

def fresh57(b,x):
    """Produce the 12-bit inverse in 24 helpers, including the result."""
    from neon_kernels import gf64_lift_data
    from low_space_inverse import erase_norm_original_basis
    from tower_inverse import norm_columns,quadratic_basis
    info=quadratic_basis(12);d=gf64_lift_data()
    apply_inplace_linear(b,x,info['to_tower'])
    r=d['raw_rank'];nr=b.alloc_qubits(6+r);n=nr[:6]
    for v,cols in zip((x[:6],x[6:]),norm_columns(6,info['delta'])):xor_linear(b,v,n,cols)
    emit_mixed_terms(b,x,nr,d['norm_terms_r'])
    z=fresh17(b,n)
    erase_norm(b,x[:6],x[6:],n,info['delta']);b.free(n)
    out=km.array([*nr[6:],*b.alloc_qubits(12-r)])
    apply_inplace_linear(b,out,d['M_rows'])
    xor_linear(b,x[:6],out,d['lin_a_cols'])
    xor_linear(b,x[6:],out,d['lin_b_cols'])
    emit_mixed_terms(b,km.array([*x,*z]),out,d['pair_terms'])
    b.cx(out[6:],out[:6])
    apply_inplace_linear(b,out,info['from_tower'])
    erase_norm_original_basis(b,out,z);b.free(z)
    apply_inplace_linear(b,x,info['from_tower'])
    return out

