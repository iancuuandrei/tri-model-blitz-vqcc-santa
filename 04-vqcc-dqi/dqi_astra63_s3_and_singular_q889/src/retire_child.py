# SPDX-License-Identifier: Apache-2.0
"""Erase w=inv0(norm3(x)) with two charged gates after its last use."""
from lowspace_field import transpositions_three
from tower_inverse import apply_inplace_linear as change,norm_columns,phase_product,phase_linear,kernel
from quantum_reciprocal import xor_linear

def retire(b,lo,hi,w,delta):
    rows=transpositions_three()
    assert len(rows)==3
    for value,to,fr in rows[:2]:
        offset=[w[j] for j in range(3) if value>>j&1]
        b.x(offset);change(b,w,to);b.x(w[1:])
        b.ccx(w[1],w[2],w[0])
        b.x(w[1:]);change(b,w,fr);b.x(offset)
    # The final transposition in its linear input coordinates is a
    # Toffoli with possibly negated controls. The target offset cancels.
    value,to,fr=rows[2]
    change(b,w,to)
    mask=b.alloc_bits(3)
    b.hmr(w[0],mask[0])
    neg=[w[j] for j in (1,2) if (to[j]&value).bit_count()%2==0]
    if neg:b.x(neg)
    b.ccz(mask[0],w[1],w[2])
    if neg:b.x(neg)
    b.hmr(w[1:],mask[1:])
    # The conditional CZ has changed the phase to mask . (to * N).
    # Transpose the linear map on the classical masks, then pay the
    # norm, which is quadratic in the unchanged parent halves.
    poly=b.alloc_bits(3);b.bit_store(poly,False)
    xor_linear(b,mask,poly,to)
    l,r=norm_columns(3,delta)
    phase_linear(b,lo,poly,l)
    phase_linear(b,hi,poly,r)
    phase_product(b,lo,hi,poly,kernel(3))
    b.free(poly);b.free(mask)