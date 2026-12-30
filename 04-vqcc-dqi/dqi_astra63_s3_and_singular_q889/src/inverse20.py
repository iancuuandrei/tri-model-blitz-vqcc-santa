# SPDX-License-Identifier: Apache-2.0
"""GF(64) inv0 with six work qubits and twenty Toffolis.

The six mixed norm products supply one additional bit r for free. A
GL(2,4) transformation of the local degree-two place puts its correction
in the low half. Only the first five scale products need the old low half.
"""
from collections import Counter
import kickmix as km
from tower_inverse import quadratic_basis,apply_inplace_linear as change,erase_norm
from quantum_reciprocal import xor_linear
from neon_kernels import emit_mixed_terms
import nested_norm_inverse as framework

# Packed controls on x=a+hb. Output word is N(x) | (r<<3).
NORM=((3,29,15),(5,43,9),(7,56,5),(6,51,14),(1,8,2),(4,32,4))
LINEAR=(15,2,14,5,2,3)
# First scale on (a,b,w), second on (b,w).
LO=((54^(6<<6),27^(5<<6),7),(45^(6<<6),54^(5<<6),6),
    (1,1<<6,2),(7,7<<6,5),(4,4<<6,4))
HI=((3^(6<<3),5^(5<<3),8),(6^(6<<3),3^(5<<3),55),
    (5^(6<<3),6^(5<<3),62),(1,1<<3,16),(7,7<<3,40),(4,4<<3,32))
CORRECTION=(1,6,7)
def inverse20(b,x,keep=False):
    info=quadratic_basis(6)
    assert info['delta']==5 and len(x)==6
    change(b,x,info['to_tower'])
    a,c=x[:3],x[3:]
    mem=b.alloc_qubits(4)
    w=mem[:3]
    xor_linear(b,x,mem,LINEAR)
    emit_mixed_terms(b,x,mem,NORM)
    if keep:
        # The surrounding inverse_closed path paid its zero debts when
        # computing the value. Do not invoke that hook during its phase pass.
        from lowspace_field import inverse_three
        inverse_three(b,w)
    else:
        framework.inverse_three(b,w)
    t=km.array([mem[3],*b.alloc_qubits(2)])
    masks=[]
    for src,half,gates in ((km.array([*x,*w]),a,LO),(km.array([*c,*w]),c,HI)):
        xor_linear(b,half,t,CORRECTION)
        emit_mixed_terms(b,src,t if gates is LO else km.array([*a,*t]),gates)
        b.swap(half,t)
        m=b.alloc_bits(3)
        b.hmr(t,m)
        masks.append(m)
    b.free(t)
    b.cx(c,a)
    if not keep:
        erase_norm(b,a,c,w,info['delta']);b.free(w)
    change(b,x,info['from_tower'])
    return (tuple(masks),w) if keep else tuple(masks)

calls=Counter()
def install():
    def dispatch(b,x):
        spare=889-b.num_allocated_qubits
        calls[spare]+=1
        assert spare>=6
        if spare>=11:
            from reduced17 import deferred17
            return deferred17(b,x)
        if spare>=10:
            from compact19 import deferred19
            return deferred19(b,x)
        from kernel19 import narrow19
        return narrow19(b,x)
    framework.inverse_six_deferred=dispatch