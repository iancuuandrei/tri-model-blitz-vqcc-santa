# SPDX-License-Identifier: Apache-2.0
"""Reorder the 19-AND inverse to use ten work qubits including the output.

The arithmetic witness is Agniv Banerjee's gf64_layout.json with coordinates
from inverse19.geometry. Only gates 8 and 3 consume any R inputs. Compute
them first, retire R3 and expose six output combinations plus one raw bit.
"""
import kickmix as km
from inverse19 import geometry,rows_from_columns_rect
from field_tensor import parity_pivot
from tower_inverse import apply_inplace_linear as change,erase_norm
from quantum_reciprocal import xor_linear
from neon_kernels import emit_mixed_terms
import nested_norm_inverse as framework

def retire(b,x,bit,raw,row):
    mask=b.alloc_bits(1)
    b.hmr(bit,mask[0])
    for i,(l,r) in enumerate(raw):
        if row>>i&1:
            a=parity_pivot(b,x[:3],l)
            c=parity_pivot(b,x[3:],r)
            b.ccz(mask[0],a,c)
            parity_pivot(b,x[3:],r);parity_pivot(b,x[:3],l)
    b.free(mask)
def compact19(b,x,keep=False):
    """Preserve x. Return inv0(x) in a fresh six-bit register."""
    to,fr,raw,ncols,rm,post,known,gates,k=geometry()
    change(b,x,to)
    p=b.alloc_qubits(6)
    emit_mixed_terms(b,x,p,[(l,r<<3,1<<i) for i,(l,r) in enumerate(raw)])
    w=b.alloc_qubits(3)
    xor_linear(b,km.array([*x,*p]),w,ncols)
    framework.inverse_three(b,w)
    change(b,p,rm)
    aux=b.alloc_qubits(1)
    a,c,w8=gates[8]
    signals=km.array([*x,*p[:4],*w])
    emit_mixed_terms(b,signals,aux,[(a,c,1)])
    assert all(not (q>>9&1) for q in known)
    assert all(not ((a|c)>>9&1) for j,(a,c,t) in enumerate(gates) if j!=8)
    retire(b,x,p[3],raw,rm[3])
    a,c,w3=gates[3]
    assert (a|c)&0x380==0x80
    emit_mixed_terms(b,km.array([*x,*p[:2],*w]),p[3:4],
                     [((a&255)|((a>>10)<<8),(c&255)|((c>>10)<<8),1)])
    cols=[sum((q>>(6+j)&1)<<i for i,q in enumerate(known)) for j in range(3)]
    rows=rows_from_columns_rect(cols+[w3,1,2,w8],6)+[1]
    change(b,km.array([*p,*aux]),rows)
    retire(b,x,aux[0],raw,rm[0]);b.free(aux)
    signals=km.array([*x,*w])
    def only(u):
        assert not u&960
        return (u&63)|((u>>10)<<6)
    for i,u in enumerate(known):
        for j,q in enumerate(signals):
            if only(u&~960)>>j&1:b.cx(q,p[i])
    emit_mixed_terms(b,signals,p,[(only(a),only(c),z) for i,(a,c,z) in enumerate(gates) if i not in (3,8)])
    change(b,p,post)
    if not keep:
        erase_norm(b,p[:3],p[3:],w,k);b.free(w)
    change(b,p,fr);change(b,x,fr)
    return (p,w) if keep else p
def deferred19(b,x):
    z=compact19(b,x)
    change(b,x,geometry()[0])
    m=b.alloc_bits(6);b.hmr(x,m)
    b.swap(x,z);b.free(z)
    return m[:3],m[3:]