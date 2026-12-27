# SPDX-License-Identifier: Apache-2.0
"""Randomize the position labels of the entire code, without touching the distribution of shots."""
import kickmix as km
from functools import cache
from math import gcd
from tower_inverse import apply_inplace_linear,rows_from_columns
field=km.GF2Field(12)
ORDER=4095
NBITS=12  # Every residue modulo 4095 can be reached.

@cache
def scale(k):
    t=field.pow(field.primitive_element,k%ORDER)
    return rows_from_columns([field.mul(t,1<<i) for i in range(12)])

def step(builder,s,m,d):
    for i,w in enumerate(s,1):
        apply_inplace_linear(builder,w,scale(i*d))
    # Roll E to the right by d. Each cycle needs one fewer swap than its length.
    g=gcd(d,ORDER)
    for i in range(g):
        for r in range(1,ORDER//g):
            a,c=m[i],m[(i+d*r)%ORDER]
            builder.cx(a,c);builder.cx(c,a);builder.cx(a,c)

def change(builder,s,m,bits,back=False):
    for i in (reversed(range(len(bits))) if back else range(len(bits))):
        builder.push_condition(bits[i])
        step(builder,s,m,(-1 if back else 1)*(1<<i))
        builder.pop_condition()

def install(v):
    native=v.emit
    def emit(builder,syndromes,masks,**kwargs):
        # HMR on clean wires gives independent fair bits and no input-dependent phase.
        q=builder.alloc_qubits(NBITS)
        bits=builder.alloc_bits(NBITS)
        builder.hmr(q,bits);builder.free(q)
        change(builder,syndromes,masks,bits)
        # Keep the old fixed translation. One of the 4095 residues has two representatives.
        rotated=[masks[-1],*masks[:-1]]
        for i,w in enumerate(syndromes,1):apply_inplace_linear(builder,w,scale(i))
        result=native(builder,syndromes,rotated,**kwargs)
        for i,w in enumerate(syndromes,1):apply_inplace_linear(builder,w,scale(-i))
        change(builder,syndromes,masks,bits,True)
        builder.bit_store(bits,False)
        builder.free(bits)
        return result
    v.emit=emit
