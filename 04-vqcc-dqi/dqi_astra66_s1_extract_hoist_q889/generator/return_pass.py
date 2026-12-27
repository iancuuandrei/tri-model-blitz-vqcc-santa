# SPDX-License-Identifier: Apache-2.0
"""Stagger three GF64 projections of the reciprocal. Keep the 12-bit input norm."""
import os
from functools import cache
import kickmix as km
from field_tensor import apply_linear, parity_pivot
from tower_inverse import (quadratic_basis, apply_inplace_linear as linear, init_norm, erase_norm,
                           phase_linear, xor_product, phase_product, erase_product, norm_columns, kernel)
from quantum_reciprocal import xor_linear
from scalar_inverse_phase import phase_inverse_six
import nested_norm_inverse as nn
from neon_kernels import gf64_lift_data
import phase_lift as lift

@cache
def embed(j,t):
    """Output of a Karatsuba multiplication at 0, infinity, 1, in the native 12-bit basis."""
    info=quadratic_basis(12)
    z=(t^(t<<6), km.GF2Field(6).mul(t,info['delta']), t<<6)[j]
    return apply_linear(info['from_tower'],z)

@cache
def output(j,t):
    return embed(j,t&63) | (embed(j,t>>6)<<12)

def project(b,w,j):
    if j==2:b.cx(w[6:],w[:6])
    return w[6:] if j==1 else w[:6]

def unproject(b,w,j):
    if j==2:b.cx(w[6:],w[:6])

def pairsign(b,p,q,pairs,w,delta):
    # A parity of arbitrary masked targets. In the tight case make one
    # nonzero coefficient the pivot, undoing the same swaps afterwards.
    if b.num_allocated_qubits < 889 and not getattr(b,'force_tight',False):
        tmp=b.alloc_qubits(1)
        b.init_and(p,q,tmp[0])
        lift.phase(b,tmp[0],pairs,w,delta)
        b.del_and(p,q,tmp[0]); b.free(tmp)
        return
    from narrow_field130 import _selected_parity_ccz
    cols=lift.columns(w,delta)
    coeff=b.alloc_bits(len(pairs)*24)
    b.bit_store(coeff,False)
    for k,(_,mask) in enumerate(pairs):
        for i,col in enumerate(cols):
            for j in col:b.cx(mask[j],coeff[k*24+i])
    _selected_parity_ccz(b,p,q,[t for t,m in pairs],coeff)
    b.free(coeff)

def stream(b,u,pairs,constant=None,scalar=None,delta=2048,negative=False):
    """Phase of sum m_j*(t_j/u), plus optional masks of inv(u), inv(norm(u)).

    Old absolute norm cost 42+66+70+42+15+4. Here it costs
    45+15+21+3*(15+25)+15+4. All zero inputs use inv0.
    """
    assert len(u)==24 and pairs
    entry=b.num_allocated_qubits
    info=quadratic_basis(12)
    d=gf64_lift_data()
    a,c=u[:12],u[12:]
    norm=b.alloc_qubits(12)
    for w,col in zip((a,c),norm_columns(12,delta)):xor_linear(b,w,norm,col)
    for w in (a,c):linear(b,w,info['to_tower'])
    tmp=b.alloc_qubits(1)
    for j in range(3):
        part=km.array([*project(b,a,j),*project(b,c,j)])
        for k,(l,r,v) in enumerate(d['norm_terms_r']):
            p=parity_pivot(b,part,l)
            q=parity_pivot(b,part,r)
            b.init_and(p,q,tmp[0])
            for i in lift.bits(embed(j,v&63)):b.cx(tmp[0],norm[i])
            if not (negative and j==0 and k==0):
                lift.phase(b,tmp[0],pairs,output(j,d['raw_to_target'][k//3]),delta)
            b.del_and(p,q,tmp[0])
            parity_pivot(b,part,r);parity_pivot(b,part,l)
        unproject(b,c,j);unproject(b,a,j)
    b.free(tmp)
    linear(b,norm,info['to_tower'])
    lo,hi=norm[:6],norm[6:]
    child=init_norm(b,lo,hi,info['delta'])
    masks=nn.inverse_six_deferred(b,child)
    nn.repay_norm_entry(b,lo,hi,info['delta'],masks)
    # z0 = (lo+hi)*child, z1=hi*child, z0+z1=lo*child
    for j in range(3):
        if j==0:b.cx(hi,lo)
        factor=hi if j==1 else lo
        z=b.alloc_qubits(6)
        xor_product(b,factor,child,z)
        part=km.array([*project(b,a,j),*project(b,c,j)])
        x=km.array([*part,*z])
        for q,w in zip(part,d['lin_a_cols']+d['lin_b_cols'],strict=True):
            lift.phase(b,q,pairs,output(j,w),delta)
        for l,r,w in d['pair_terms']:
            p,q,moves=lift.pivots(b,x,l,r)
            pairsign(b,p,q,pairs,output(j,w),delta)
            for i,k in reversed(moves):b.cx(x[i],x[k])
        if constant is not None:
            b.cx(part[6:],part[:6])
            for h,m in zip((part[:6],part[6:]),(constant[:12],constant[12:])):
                phase_product(b,h,z,m,[(l,r,embed(j,w)) for l,r,w in kernel(6)])
            b.cx(part[6:],part[:6])
        if scalar is not None and j<2:
            phase_linear(b,z,scalar,[apply_linear(info['from_tower'],1<<(6*j+i)) for i in range(6)])
        unproject(b,c,j);unproject(b,a,j)
        erase_product(b,factor,child,z); b.free(z)
        if j==0:b.cx(hi,lo)
    linear(b,child,quadratic_basis(6)['to_tower'])
    cm=b.alloc_bits(6);b.hmr(child,cm);b.free(child)
    active=b.alloc_bits(1);b.bit_store(active,False);b.bit_store(active[0],True,control=cm)
    b.push_condition(active[0])
    old=init_norm(b,lo,hi,info['delta'])
    phase_inverse_six(b,old,cm)
    erase_norm(b,lo,hi,old,info['delta']);b.free(old)
    b.pop_condition();b.free(active);b.free(cm)
    for w in (a,c,norm):linear(b,w,info['from_tower'])
    erase_norm(b,a,c,norm,delta);b.free(norm)
    assert b.num_allocated_qubits==entry

def install(v, ce, inst, npc):
    if os.getenv('DQI_BASE')=='1':return
    import stack_core as sc
    A,O=v.P.Arithmetic,v.P.DirectArithmetic
    oldmulti=ce.restore_multi
    oldsingle=O.restore_with_shared_norm
    def affine(builder,source,targets=(),constant_mask=None,delta=2048):
        stream(builder,source,list(targets),constant_mask,None,delta)
        sc.counts['affine']+=1
        sc.counts['stream220']+=1
    def restore(orig,b,u,targets,next_words,next_records,*,chart=None):
        if next_words:return oldmulti(orig,b,u,targets,next_words,next_records)
        assert not next_records and orig is O
        delta=targets[0][1].delta
        heads=[A.emit_prefix(b,u,w,delta) for w,_ in targets]
        pairs=[]
        scalar=None
        for (w,r),h in zip(targets,heads,strict=True):
            assert id(b)==r.builder_id and not r.closed and r.source==tuple(u) and r.target==tuple(w)
            b.cz(r.old_target_mask,w);b.free(r.old_target_mask)
            b.cx(u[12:],u[:12])
            phase_product(b,u,w,km.array([*r.adjoint_masks[0],*r.adjoint_masks[1]]),A.tensor24(delta))
            b.cx(u[12:],u[:12])
            for m in r.adjoint_masks:b.free(m)
            if r.inverse_norm_mask is not None:
                assert scalar is None
                scalar=r.inverse_norm_mask
            pairs.append((w,h.old_target_mask))
            r.closed=True
        # S1 #66 (2026-12-27). The final pivot has a scalar phase only.
        if chart is None:
            stream(b,u,pairs,None,scalar,delta)
        else:
            from s1_dual import finish
            assert chart==16 and delta==2048
            finish(b,u,pairs,None,scalar,chart)
        if scalar is not None:b.free(scalar)
        for h in heads:A.free_product_mask(b,h)
        sc.counts['no_next_'+str(len(targets))]+=1
        if chart is None:sc.counts['stream220']+=1
    def single(builder,source,target,record,*,next_word=None,next_input_record=None):
        if next_word is not None:
            return oldsingle(builder,source,target,record,next_word=next_word,next_input_record=next_input_record)
        assert next_input_record is None
        return restore(O,builder,source,[(target,record)],[],[])
    A.phase_affine_quotient=affine
    ce.restore_multi=restore
    O.restore_with_shared_norm=single
