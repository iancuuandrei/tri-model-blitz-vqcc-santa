# SPDX-License-Identifier: Apache-2.0
# S1 #66, 2026-12-27. Extends Syed Asad Ali's v12 solver and the Apache-2.0
# Council 5 build. Uses its GF(16) Karatsuba and two existing mask contracts.
"""Fuse an aligned extractor boundary with the existing pivot norm.

For u=a+b theta, d=c+e theta and projection P(v)=p*v.lo+q*v.hi,
P(u*d)=a*(p*c+q*e)+b*(q*c+(2048*p+q)*e).
The two outputs are the coefficients of a single dual number product.
The high coefficient has only a binary linear change to reach the e chart.
"""
from functools import cache
import kickmix as km
import extension24_tensor as base
from tower_inverse import (
    rows_from_columns, apply_inplace_linear as change, norm_columns,
    erase_norm, phase_product, kernel, quadratic_basis, init_norm)
from field_tensor import accumulate_product, invert_binary_columns
from quantum_reciprocal import xor_linear

F = km.GF2Field(12)
mul = F.mul
MASK = 4095
DELTA = 2048

def dual(x,y):
    a,b=x&MASK,x>>12
    c,d=y&MASK,y>>12
    return mul(a,c) | ((mul(a,d)^mul(b,c))<<12)

@cache
def tensor():
    # A primitive element of GF(4096) has cubic degree over GF(16).
    # Its lift t + eps has minimal polynomial minpoly(t)^2.
    beta=next(z for z in range(2,4096) if F.pow(z,4)^z^1==0)
    sub=[F.pow(beta,i) for i in range(4)]
    def embed(x):return base.compose(x,sub)
    powers=[1]
    for _ in range(10):powers.append(dual(powers[-1],4096|2))
    basis=[dual(v,c) for v in powers[:6] for c in sub]
    polys=base.inverse_columns(basis)
    mat=base.interpolate_matrix(11)
    terms=[]
    for pt in range(11):
        ev=[0]*4
        for bit in range(24):
            p=base.apply(polys,1<<bit)
            z=0
            for i in reversed(range(6)):
                z=base.small_mul(z,pt)^((p>>(4*i))&15)
            for i in range(4):ev[i]|=((z>>i)&1)<<bit
        weight=0
        for i,col in enumerate(powers):weight^=dual(embed(mat[i][pt]),col)
        for x,y,z in base.small_tensor():
            terms.append((base.compose(x,ev),base.compose(y,ev),dual(weight,embed(z))))
    assert len(terms)==99 and all(x and y and z for x,y,z in terms)
    for i in range(24):
        for j in range(24):
            assert base.tensor_value(terms,1<<i,1<<j)==dual(1<<i,1<<j)
    return tuple(terms)

@cache
def plan(node):
    import rank_one_endpoint as end
    import confluent_ext as ce
    assert end.data()[node]['fully_split']
    c0,c1=end.chart(node)['c']
    c=c0|(c1<<12)
    def g(word):
        r=ce._ksqrt(word)
        return ce._kmul(c,r)^r^(r>>12)
    axis=g(1) or g(4096)
    bit=0 if axis&MASK else 12
    def coefficient(word):
        z=g(word)
        v=mul((z>>bit)&MASK,F.invert((axis>>bit)&MASK))
        assert ce._kmul(axis,v)==z
        return mul(v,v)
    p,q=coefficient(1),coefficient(4096)
    def coord(d):
        lo,hi=d&MASK,d>>12
        return ((mul(q,lo)^mul(mul(DELTA,p)^q,hi))
                |((mul(p,lo)^mul(q,hi))<<12))
    cols=[coord(1<<i) for i in range(24)]
    undo=invert_binary_columns(cols)
    terms=tuple((a,b,(z&MASK)|(ce._kmul(axis,ce._sqrt(z>>12))<<12))
                for a,b,z in tensor())
    # Check the emitted chart against the baseline on every mixed monomial.
    # The low output depends on u alone and is certified by tensor().
    expected=end.endpoint_terms(node,False)
    for i in range(24):
        u=1<<i
        for j,dxy in enumerate(cols):
            l=(u&MASK)|((dxy&MASK)<<12)
            r=(u>>12)|(dxy&~MASK)
            assert base.tensor_value(terms,l,r)==base.tensor_value(expected,u,1<<j)<<12
    return rows_from_columns(cols),undo,terms

def chart_norm(b,u,d,e,node):
    """Add the chart endpoint to e and return a cleanly initialized N(u)."""
    forward,reverse,terms=plan(node)
    norm=b.alloc_qubits(12)
    change(b,d,forward)
    accumulate_product(b,km.array([*u[:12],*d[:12]]),km.array([*u[12:],*d[12:]]),
                       km.array([*norm,*e]),terms)
    change(b,d,reverse)
    for half,cols in zip((u[:12],u[12:]),norm_columns(12,DELTA)):
        xor_linear(b,half,norm,cols)
    return norm

def forward(O,b,u,d,e,node):
    """The potential is symmetric in the selected pair, so the tail swap may precede it."""
    from carry_flip import ReciprocalHeads
    A=O.A
    norm=chart_norm(b,u,d,e,node)
    debt=A.Prior.inverse_twelve_deferred(b,norm)
    A._repay_norm_source_masks(b,u,debt,DELTA)
    tmp=b.alloc_qubits(12)
    masks=[]
    for part in (u[:12],u[12:]):
        A.xor_product(b,part,norm,tmp)
        b.swap(part,tmp)
        m=b.alloc_bits(12)
        b.hmr(tmp,m)
        masks.append(m)
    b.free(tmp)
    b.cx(u[12:],u[:12])
    erase_norm(b,u[:12],u[12:],norm,DELTA)
    b.free(norm)
    old=A.InverseRecord(id(b),tuple(u),tuple(masks))
    return ReciprocalHeads(old,A.emit_prefix(b,u,d),A.emit_prefix(b,u,e)),None

def finish(b,u,pairs,constant,scalar,node):
    """Use e in its original phase first. Add the chart only on the norm rebuild."""
    import phase_lift as lift
    import gf24_nested_norm as A
    import last_return_retained_norm as last
    from scalar_inverse_phase import phase_inverse_six
    import stack_core as sc
    assert b.num_allocated_qubits in (864,865)
    d,e=pairs[0][0],pairs[1][0]
    z=lift.norm_paid(b,u,pairs,DELTA)
    if b.num_allocated_qubits==876:
        from lift64 import inverse12
        debts,child=inverse12(b,z,keep_child=True)
        sc.counts['s1_transformed_keep']+=1
    else:
        debts,child=last.inverse_twelve_keep_child(b,z)
    A._repay_norm_source_masks(b,u,debts,DELTA)
    if constant is not None:
        b.cx(u[12:],u[:12])
        for x,m in ((u[:12],constant[:12]),(u[12:],constant[12:])):
            phase_product(b,x,z,m,kernel(12))
        b.cx(u[12:],u[:12])
    if scalar is not None:b.cz(scalar,z)
    lift.emit(b,u,z,pairs,DELTA)
    # No later sign reads the old e. The norm, in contrast, must be
    # reconstructed to retire z and its retained child.
    info=quadratic_basis(12)
    change(b,z,info['to_tower'])
    m=b.alloc_bits(12)
    b.hmr(z,m)
    b.free(z)
    y=chart_norm(b,u,d,e,node)
    change(b,y,info['to_tower'])
    lo,hi=y[:6],y[6:]
    b.cx(hi,lo)
    phase_product(b,lo,child,m[:6],kernel(6))
    b.cx(hi,lo)
    phase_product(b,hi,child,m[6:],kernel(6))
    b.free(m)
    change(b,child,quadratic_basis(6)['to_tower'])
    cm=b.alloc_bits(6)
    b.hmr(child,cm)
    b.free(child)
    active=b.alloc_bits(1)
    b.bit_store(active,False)
    b.bit_store(active[0],True,control=cm)
    b.push_condition(active[0])
    c=init_norm(b,lo,hi,info['delta'])
    phase_inverse_six(b,c,cm)
    erase_norm(b,lo,hi,c,info['delta'])
    b.free(c)
    b.pop_condition()
    b.free(active)
    b.free(cm)
    change(b,y,info['from_tower'])
    erase_norm(b,u[:12],u[12:],y,DELTA)
    b.free(y)
    sc.counts['s1_chart_return']+=1
    if constant is not None:sc.counts['affine']+=1

def prefix_source(src):
    """Apply after the parent's node-16 substitution. Keep its nonflip boundary."""
    line='if a in (7, 8, 9, 10, 11, 12, 13, 14, 15):aligned.update(self,W1,W2,carry,a,False)'
    call='(flip_payment.forward if a<=15 else _divide_two_fused16)(self.Original, b, W1, carry, W2)'
    assert src.count(line)==src.count(call)==1
    return src.replace(line,'import s1_dual').replace(
        call,'(s1_dual.forward(self.Original,b,W1,carry,W2,a) if 7<=a<=15 else '+call+')')
