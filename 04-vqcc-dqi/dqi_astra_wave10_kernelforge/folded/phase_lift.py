# SPDX-License-Identifier: Apache-2.0
"""GF(4) paired multiplication in a phase, using the norm gates for the correction."""
from functools import cache
from collections import Counter
import kickmix as km
import neon_kernels as n
from tower_inverse import norm_columns
from quantum_reciprocal import xor_linear
from field_tensor import parity_pivot
counts=Counter()

def bits(a):
    while a:
        j=a&-a
        yield j.bit_length()-1
        a^=j

@cache
def columns(w,delta):
    import gf24_nested_norm as A
    # w encodes (source_lo * z, source_hi * z). Conjugate before multiplication.
    a=w^(w>>12)
    return tuple(tuple(bits(A.mul24(a,1<<i,delta))) for i in range(24))

def phase(b,p,pairs,w,delta):
    if not w:return
    # Free CZ(p, <mask, M_w * target>) via a classical dot product for each qubit.
    m=b.alloc_bits(1)
    b.bit_store(m,False)
    for i,ids in enumerate(columns(w,delta)):
        for t,mask in pairs:
            for j in ids:b.cx(mask[j],m[0])
            b.ccz(m[0],p,t[i])
            b.bit_store(m,False)
    b.free(m)

def pivots(b,x,u,v):
    # Reversible row operations put two independent forms on distinct wires.
    a=next(bits(u))
    if (v>>a)&1:
        v^=u
        toggle=True
    else:toggle=False
    c=next(bits(v))
    moves=[(i,a) for i in bits(u^(1<<a))]+[(i,c) for i in bits(v^(1<<c))]
    if toggle:moves.append((a,c))
    for j,k in moves:b.cx(x[j],x[k])
    return x[a],x[c],moves

def norm_paid(b,u,pairs,delta):
    # raw_p = (a0*b0) + (a1*b1) + ((a0+a1)*(b0+b1)).
    # Apply its trilinear phase while these products are physically available.
    t=b.alloc_qubits(12)
    if not pairs:raise ValueError("absent phase mask")
    tmp=b.alloc_qubits(1)
    d=n.gf4096_lift_data()
    for i,(l,r,w) in enumerate(d['norm_terms_r']):
        a=parity_pivot(b,u,l)
        c=parity_pivot(b,u,r)
        b.init_and(a,c,tmp[0])
        for j in bits(w&4095):b.cx(tmp[0],t[j])
        phase(b,tmp[0],pairs,d['raw_to_target'][i//3],delta)
        b.del_and(a,c,tmp[0])
        parity_pivot(b,u,r)
        parity_pivot(b,u,l)
    b.free(tmp)
    for part,cols in zip((u[:12],u[12:]),norm_columns(12,delta)):xor_linear(b,part,t,cols)
    counts['norm_with_raw_phase']+=1
    return t

def emit(b,u,z,pairs,delta=2048):
    """Emit the 70 nonlinear terms plus linear columns. norm_paid pays the remainder."""
    d=n.gf4096_lift_data()
    x=km.array([*u,*z])
    for q,w in zip(u,d['lin_a_cols']+d['lin_b_cols'],strict=True):phase(b,q,pairs,w,delta)
    tmp=b.alloc_qubits(1)
    for l,r,w in d['pair_terms']:
        p,q,moves=pivots(b,x,l,r)
        b.init_and(p,q,tmp[0])
        phase(b,tmp[0],pairs,w,delta)
        b.del_and(p,q,tmp[0])
        for a,c in reversed(moves):b.cx(x[a],x[c])
    b.free(tmp)
    counts['paired_inverse_phase']+=1
    counts['primitives_saved']+=14
