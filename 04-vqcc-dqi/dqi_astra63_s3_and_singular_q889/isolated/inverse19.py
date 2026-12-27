# SPDX-License-Identifier: Apache-2.0
"""A native GF(64) reciprocal from a 6 + 3 + 10 AND certificate.

Agniv Banerjee (SomeJoint), pro_q2_897, supplied the Boolean certificate
gf64_layout.json. This adapter derives and tests its linear coordinates.
It never imports an assembled circuit.
"""
from functools import cache
from pathlib import Path
import json
import kickmix as km
from field_tensor import apply_linear,invert_binary_columns,parity_pivot
from tower_inverse import rows_from_columns,apply_inplace_linear,quadratic_basis
from quantum_reciprocal import xor_linear
from neon_kernels import emit_mixed_terms

def parity(w):return w.bit_count()&1

@cache
def geometry():
    g=km.GF2Field(3)
    f=km.GF2Field(6)
    d=json.loads(Path(__file__).with_name('gf64_layout.json').read_text())
    # F_64 = F_8[h], h²=h+k. Enumerate embeddings to certify the supplied chart.
    h=next(a for a in range(64) if f.pow(a,8)^a==1)
    masks=[1,7,4,5,6,3]
    def proj(m,x):
        return sum(parity(m & g.mul(x,1<<j))<<j for j in range(3))
    raw=[(proj(m,6),proj(m,g.invert(6))) for m in masks]
    def product_bits(x):
        return sum((parity(l&x)&parity(r&(x>>3)))<<i for i,(l,r) in enumerate(raw))
    rm=d['raw_rows']
    post=rows_from_columns(d['output_inverse_columns'])
    known=[e>>1&8191 for e in d['outputs']]
    gates=[(l>>1,r>>1,sum((e>>(16+j)&1)<<i for i,e in enumerate(d['outputs']))) for j,(l,r) in enumerate(d['gates'])]
    assert len(gates)==10 and all(l and r and w for l,r,w in gates)
    assert not any(e&1 for e in d['outputs'])
    for beta in range(2,64):
        if f.pow(beta,3)^beta^1:continue
        lo=[1,beta,f.mul(beta,beta)]
        cols=lo+[f.mul(h,x) for x in lo]
        to=invert_binary_columns(cols)
        k=apply_linear(to,f.mul(h,h)^h)
        assert k<8
        def norm(x):
            a,c=x&7,x>>3
            return g.mul(a,a)^g.mul(a,c)^g.mul(k,g.mul(c,c))
        def evaluate(x):
            r=apply_linear(rm,product_bits(x))
            n=norm(x)
            w=g.invert(n) if n else 0
            inp=x|((r&15)<<6)|(w<<10)
            y=(r>>4)^apply_linear(known,inp)
            for l,r,t in gates:
                if parity(l&inp)&parity(r&inp):y^=t
            return apply_linear(post,y)
        if all(evaluate(apply_linear(to,x))==apply_linear(to,f.invert(x) if x else 0) for x in range(64)):
            break
    else: raise ValueError('incompatible tower')
    # Obtain the linear combination of raw products representing a*b.
    basis={}
    for x in range(64):
        key=product_bits(x);out=g.mul(x&7,x>>3)
        while key:
            j=key.bit_length()-1
            if j not in basis:basis[j]=(key,out);break
            key^=basis[j][0];out^=basis[j][1]
        else:assert not out
    def resolve(x):
        a=0
        while x:
            m,y=basis[x.bit_length()-1];a^=y;x^=m
        return a
    ncols=[norm(1<<j) for j in range(6)]+[resolve(1<<j) for j in range(6)]
    assert all(norm(x)==apply_linear(rows_from_columns_rect(ncols,3),x|(product_bits(x)<<6)) for x in range(64))
    return to,rows_from_columns(cols),raw,ncols,rm,post,known,gates,k

def rows_from_columns_rect(cols,n):
    return [sum((c>>bit&1)<<j for j,c in enumerate(cols)) for bit in range(n)]

def fresh19(b,x,keep_w=False):
    """Preserve x and write inv0(x) in a fresh six-bit register, 13 helpers.
    If keep_w=True, also return w = N_3(x)^{-1} in the internal tower basis (to, fr, k).
    """
    import nested_norm_inverse as nni
    from tower_inverse import erase_norm
    to,fr,raw,ncols,rm,post,known,gates,k=geometry()
    apply_inplace_linear(b,x,to)
    p=b.alloc_qubits(6)
    emit_mixed_terms(b,x,p,[(l,r<<3,1<<i) for i,(l,r) in enumerate(raw)])
    w=b.alloc_qubits(3)
    xor_linear(b,km.array([*x,*p]),w,ncols)
    nni.inverse_three(b,w)
    apply_inplace_linear(b,p,rm)
    aux=p[:4]
    target=km.array([*p[4:],*b.alloc_qubits(4)])
    signals=km.array([*x,*aux,*w])
    for i,pat in enumerate(known):
        for j,q in enumerate(signals):
            if pat>>j&1:b.cx(q,target[i])
    emit_mixed_terms(b,signals,target,gates)
    masks=b.alloc_bits(4)
    b.hmr(aux,masks)
    b.free(aux)
    for i,(l,r) in enumerate(raw):
        a=parity_pivot(b,x[:3],l)
        c=parity_pivot(b,x[3:],r)
        for j,row in enumerate(rm[:4]):
            if row>>i&1:b.ccz(masks[j],a,c)
        parity_pivot(b,x[3:],r)
        parity_pivot(b,x[:3],l)
    b.free(masks)
    apply_inplace_linear(b,target,post)
    if not keep_w:
        erase_norm(b,target[:3],target[3:],w,k)
        b.free(w)
    apply_inplace_linear(b,target,fr)
    apply_inplace_linear(b,x,fr)
    return (target,w) if keep_w else target


def fresh59(b,x):
    """Fuse the 19-AND cubic leaf with the GF(4) pair lift. Peak 24 helpers."""
    from neon_kernels import gf64_lift_data
    from low_space_inverse import erase_norm_original_basis
    from tower_inverse import norm_columns,erase_norm
    info=quadratic_basis(12)
    d=gf64_lift_data()
    apply_inplace_linear(b,x,info['to_tower'])
    r=d['raw_rank']
    nr=b.alloc_qubits(6+r)
    n=nr[:6]
    for v,cols in zip((x[:6],x[6:]),norm_columns(6,info['delta'])):xor_linear(b,v,n,cols)
    emit_mixed_terms(b,x,nr,d['norm_terms_r'])
    z=fresh19(b,n)
    erase_norm(b,x[:6],x[6:],n,info['delta'])
    b.free(n)
    out=km.array([*nr[6:],*b.alloc_qubits(12-r)])
    apply_inplace_linear(b,out,d['M_rows'])
    xor_linear(b,x[:6],out,d['lin_a_cols'])
    xor_linear(b,x[6:],out,d['lin_b_cols'])
    emit_mixed_terms(b,km.array([*x,*z]),out,d['pair_terms'])
    b.cx(out[6:],out[:6])
    apply_inplace_linear(b,out,info['from_tower'])
    erase_norm_original_basis(b,out,z)
    b.free(z)
    apply_inplace_linear(b,x,info['from_tower'])
    return out
