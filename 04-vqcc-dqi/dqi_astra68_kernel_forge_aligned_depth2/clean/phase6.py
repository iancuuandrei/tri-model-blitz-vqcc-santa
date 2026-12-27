# Council 5 build 55, modified 2026-12-27. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""A 76-Toffoli quotient phase with one retained three-bit norm.

Derived for the twelve-bit inverse closure, independently of the 24-bit
phase consumer. Credit to Syed Asad Ali for the retained-child construction
and Arena Neon for the five-place GF(4) norm/pair decomposition.
"""
import json
from functools import cache
import kickmix as km
from tower_inverse import norm_columns,quadratic_basis,apply_inplace_linear,phase_product,init_norm,erase_norm,kernel
from quantum_reciprocal import xor_linear
from field_tensor import apply_linear,parity_pivot
from phase_lift import bits,pivots
from neon_kernels import gf64_lift_data
import nested_norm_inverse as nni

F=km.GF2Field(12)
calls=0
compact_calls=0
@cache
def columns(w,power):
    assert 0<w<4096 and power>0 and power&(power-1)==0
    # In the quadratic extension conjugation maps (a,b) to (a+b,b).
    basis=quadratic_basis(12)['from_tower']
    v=F.pow(apply_linear(basis,w^(w>>6)),power)
    return [tuple(bits(F.mul(1<<j,v))) for j in range(12)]

def pay(b,p,targets,w,inverse_mask=None):
    if not w:return
    if inverse_mask is not None:
        for j in columns(w,1)[0]:b.cz(inverse_mask[j],p)
    control=b.alloc_bits(1)
    b.bit_store(control,False)
    for x,mask,power in targets:
        for i,col in enumerate(columns(w,power)):
            for j in col:b.cx(mask[j],control[0])
            b.ccz(control[0],p,x[i])
            b.bit_store(control,False)
    b.free(control)

def phase(b,source,targets,base,negative=False,inverse_mask=None):
    global calls,compact_calls
    assert len(source)==12 and targets and all(len(w)==len(m)==12 for w,m,_ in targets)
    assert len(set([*source,*(q for w,m,_ in targets for q in w)]))==12*(1+len(targets))
    calls+=1
    entry=b.num_allocated_qubits
    info=quadratic_basis(12)
    d=gf64_lift_data()
    apply_inplace_linear(b,source,info['to_tower'])
    left,right=source[:6],source[6:]
    norm=b.alloc_qubits(6)
    temp=b.alloc_qubits(1)
    for i,(l,r,w) in enumerate(d['norm_terms_r']):
        a=parity_pivot(b,source,l)
        c=parity_pivot(b,source,r)
        b.init_and(a,c,temp[0])
        for j in bits(w&63):b.cx(temp[0],norm[j])
        if not (negative and i==0):pay(b,temp[0],targets,d['raw_to_target'][i//3],inverse_mask)
        b.del_and(a,c,temp[0])
        parity_pivot(b,source,r)
        parity_pivot(b,source,l)
    b.free(temp)
    for half,cols in zip((left,right),norm_columns(6,info['delta'])):xor_linear(b,half,norm,cols)
    from kernel19 import narrow19 as inverse20
    masks,child=inverse20(b,norm,keep=True)
    compact_calls+=1
    nni.repay_norm_entry(b,left,right,info['delta'],masks)
    # At most ten extra wires here. A 12-wire peak occurs during
    # the GF(64) inverse. No extra storage for the five correction bits.
    x=km.array([*source,*norm])
    for q,w in zip(source,d['lin_a_cols']+d['lin_b_cols'],strict=True):pay(b,q,targets,w,inverse_mask)
    temp=b.alloc_qubits(1)
    for l,r,w in d['pair_terms']:
        p,q,steps=pivots(b,x,l,r)
        b.init_and(p,q,temp[0])
        pay(b,temp[0],targets,w,inverse_mask)
        b.del_and(p,q,temp[0])
        for i,j in reversed(steps):b.cx(x[i],x[j])
    b.free(temp)
    ch_info=quadratic_basis(6)
    apply_inplace_linear(b,norm,ch_info['to_tower'])
    inv_mask=b.alloc_bits(6)
    b.hmr(norm,inv_mask)
    b.free(norm)
    old=init_norm(b,left,right,info['delta'])
    apply_inplace_linear(b,old,ch_info['to_tower'])
    lo,hi=old[:3],old[3:]
    b.cx(hi,lo)
    phase_product(b,lo,child,inv_mask[:3],kernel(3))
    b.cx(hi,lo)
    phase_product(b,hi,child,inv_mask[3:],kernel(3))
    b.free(inv_mask)
    from retire_child import retire
    retire(b,lo,hi,child,ch_info['delta'])
    b.free(child)
    apply_inplace_linear(b,old,ch_info['from_tower'])
    erase_norm(b,left,right,old,info['delta'])
    b.free(old)
    apply_inplace_linear(b,source,info['from_tower'])
    assert b.num_allocated_qubits==entry

def install(v):
    original=v.Phase.Unguarded
    assert original.phase_quotients12.__module__=='quotient_phase84'
    original.phase_quotients12=lambda builder,source,targets:phase(builder,source,targets,original)

