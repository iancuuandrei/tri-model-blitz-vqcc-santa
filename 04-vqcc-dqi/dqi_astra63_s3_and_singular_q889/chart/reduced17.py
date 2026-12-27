# SPDX-License-Identifier: Apache-2.0
"""Reschedule the Wave 10 eight-product final layer on only eleven extra wires.

A retired truth table need only be quadratic in the surviving *physical*
signals. It can have degree higher than two in the original inputs.
"""
from functools import cache
from itertools import combinations
import kickmix as km
from half_search import lin,pack,rref,rowrep
from inverse17 import GATES
from inverse19 import geometry
from tower_inverse import apply_inplace_linear as change,quadratic_basis
from quantum_reciprocal import xor_linear
from neon_kernels import emit_mixed_terms
import nested_norm_inverse as framework

ORDER=(5,3,4,7,6,2,1,0)

def coordinates(v,rows):
    sol=rowrep(v,rows)
    assert sol is not None
    return sol[0]

def products(rows):
    return rows+[a&b for a,b in combinations(rows,2)]

@cache
def schedule():
    x,w,c,d=[pack(i) for i in range(4)]
    outputs=[u^v for u,v in zip(c,d)]+d
    raw=[lin(x[:3],u)&lin(x[3:],v) for u,v in geometry()[2]]
    base=x+w+raw
    controls=[(lin(base,l),lin(base,r)) for l,r,_ in GATES]
    values=[a&b for a,b in controls]
    live=base
    steps=[]
    for h,i in enumerate(ORDER):
        left,right=[coordinates(v,live) for v in controls[i]]
        post=live+[values[i]]
        assert len(post)==len(rref(post))<=17
        future=ORDER[h+1:]
        need=[v for u in future for v in controls[u]]
        partial=[z^lin(values,sum(1<<j for j in future if GATES[j][2]>>k&1))
                 for k,z in enumerate(outputs)]
        nxt=list(rref(x+need+partial)) if future else x+outputs
        # Construct a flag of extensions, each quadratic over earlier rows.
        # Erase the extensions in reverse order after changing coordinates.
        full=nxt[:]
        erasures=[]
        while len(full)<len(post):
            pivots=products(full)
            t=len(pivots)
            for z in post:
                if rowrep(z,full) is not None:continue
                ans=rowrep(z,pivots)
                if ans is None:
                    pivots.append(z)
                    continue
                mask=ans[0]&((1<<t)-1)
                v=lin(pivots[:t],mask)
                if rowrep(v,full) is None:
                    full.append(v)
                    erasures.append(mask)
                    break
            else:raise ArithmeticError('no quadratic phase payment')
        mat=[coordinates(u,post) for u in full]
        assert len(rref(mat))==len(post)
        steps.append(((left,right,1<<len(live)),mat,erasures))
        live=nxt
    assert live==x+outputs
    return steps

def reduced17(b,x,negative=False):
    """Preserve x and return its inverse in a fresh six-bit register."""
    to,fr,raw,ncols,_,_,_,_,k=geometry()
    assert k==5 and tuple(to)==tuple(quadratic_basis(6)['to_tower'])
    change(b,x,to)
    w=b.alloc_qubits(3)
    r=b.alloc_qubits(6)
    emit_mixed_terms(b,x,r,[(l,u<<3,1<<i) for i,(l,u) in enumerate(raw)])
    xor_linear(b,km.array([*x,*r]),w,ncols)
    framework.inverse_three(b,w)
    temp=b.alloc_qubits(2)
    q=km.array([*x,*w,*r,*temp])
    for term,mat,erasures in schedule():
        emit_mixed_terms(b,q,q,[term])
        change(b,q[:len(mat)],mat)
        for h,mask in reversed(list(enumerate(erasures))):
            j=len(mat)-len(erasures)+h
            m=b.alloc_bits(1)
            b.hmr(q[j],m[0])
            if not negative:
                for i in range(j):
                    if mask>>i&1:b.cz(m[0],q[i])
                for i,(a,c) in enumerate(combinations(range(j),2),j):
                    if mask>>i&1:b.ccz(m[0],q[a],q[c])
            b.free(m)
    b.free(q[12:])
    z=q[6:12]
    change(b,x,fr);change(b,z,fr)
    return z

def deferred17(b,x):
    z=reduced17(b,x)
    change(b,x,geometry()[0])
    m=b.alloc_bits(6);b.hmr(x,m)
    b.swap(x,z);b.free(z)
    return m[:3],m[3:]