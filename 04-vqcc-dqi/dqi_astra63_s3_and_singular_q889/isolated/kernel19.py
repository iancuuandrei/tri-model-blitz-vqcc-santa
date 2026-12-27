# SPDX-License-Identifier: Apache-2.0
"""Deferred inv0 in GF(64). Six inputs, six clean work qubits and 19 CCX.
The incoming basis and return masks agree with the parent of inverse20.
"""
from functools import cache
from itertools import combinations
import kickmix as km
from narrow19 import geometry,trial,rep
from half_search import lin
from tower_inverse import apply_inplace_linear as change,quadratic_basis,erase_norm
from neon_kernels import emit_mixed_terms
import nested_norm_inverse as framework

@cache
def schedule():
    x,w,a,b,pairs,nr,init,signals=geometry()
    # Six quadratic forms stored as the norm and three additional projections.
    raw=[(i,j,1<<k) for k,(i,j) in enumerate(pairs)]
    norm=[1<<k for k in range(6)]+nr
    steps=trial((0,1,2,3))
    assert steps
    # Of the six rank-one products for b/N, the second GF8 coordinate
    # times the second coordinate of W was produced in the previous step.
    g=[lin(x[3:],i)&lin(w,i)for i in range(2,8)]
    rows=[rep(v,g)for v in b]
    assert rows==[42,45,54]
    terms=[(i,i<<3,sum(((t>>(i-2))&1)<<j for j,t in enumerate(rows))) for i in range(3,8)]
    return raw,norm,steps,terms

def narrow19(b,x,keep=False):
    info=quadratic_basis(6)
    assert info['delta']==5 and len(x)==6
    raw,norm,steps,terms=schedule()
    change(b,x,info['to_tower'])
    aux=b.alloc_qubits(6)
    q=km.array([*x,*aux])
    emit_mixed_terms(b,x,aux,raw)
    change(b,q,norm)
    # Send the two original source coordinates to the parent's linear
    # phase mask before inv3. This also frees two clean wires for its
    # optional incoming zero-test hook, even at the 12-wire cap.
    kind,mat,_=steps[0]
    assert kind=='retire' and mat[-2:]==[1,2] and mat[4:7]==[64,128,256]
    change(b,q,mat)
    debts=b.alloc_bits(6);b.bit_store(debts,False)
    b.hmr(q[10:],debts[:2]);b.free(aux[4:])
    if keep:
        from lowspace_field import inverse_three
        inverse_three(b,q[4:7])
    else:framework.inverse_three(b,q[4:7])
    aux=km.array([*aux[:4],*b.alloc_qubits(2)])
    q=km.array([*x,*aux])
    for step in steps[1:]:
        kind=step[0]
        if kind=='append':
            _,l,r,t=step
            emit_mixed_terms(b,q[:t],q[t:t+1],[(l,r,1)])
        elif kind=='replace':
            _,mat,mask=step
            change(b,q[:len(mat)],mat)
            assert not mask&3
            emit_mixed_terms(b,q[:2],q[2:len(mat)],[(1,2,mask>>2)])
        else:
            assert kind=='retire'
            _,mat,erase=step
            change(b,q[:len(mat)],mat)
            for h,mask in reversed(list(enumerate(erase))):
                j=len(mat)-len(erase)+h
                m=b.alloc_bits(1);b.hmr(q[j],m[0])
                for i in range(j):
                    if (mask>>i)&1:b.cz(m[0],q[i])
                for i,(l,r) in enumerate(combinations(range(j),2),j):
                    if (mask>>i)&1:b.ccz(m[0],q[l],q[r])
                for k in range(6):
                    if mask>>(j*(j+1)//2+k)&1:b.cx(m[0],debts[k])
                b.free(m)
    # Live state is (a*W, b, W, P2, 0, 0).
    b.swap(q[9],q[10])
    emit_mixed_terms(b,q[3:9],q[9:12],terms)
    b.swap(q[3:6],q[9:12])
    m=b.alloc_bits(3);b.hmr(q[9:12],m)
    b.cx(m,debts[3:]);b.free(m)
    b.free(aux[3:])
    w=aux[:3]
    b.cx(x[3:],x[:3])
    if not keep:
        erase_norm(b,x[:3],x[3:],w,5);b.free(w)
    change(b,x,info['from_tower'])
    masks=(debts[:3],debts[3:])
    return (masks,w) if keep else masks
