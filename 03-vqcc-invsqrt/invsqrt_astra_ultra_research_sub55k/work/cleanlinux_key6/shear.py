# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""HMR + CANDC 6.5-T exact replacement for the q18 inverse digit (-0.5 T vs 7.0-T shear).

Holds a = m0, b = m0 ^ m1(x, m0), then overwrites a with m0 ^ m2'(x, b) where m2' depends
only on (x, b). Output q18 has exact symplectic rank 3 in (x, b, a) on all 95 care states.
Uncomputing a via HMR costs 0 T; uncomputing b via HMR + CANDC(m0) costs 0.5 T expected.
"""
from logic import evaluate

def restore18(c,inputs,target):
    x=list(inputs)
    a,b=c.alloc(2)
    def term(xs,A,B,tgt=None,phase=None):
        if phase is None:
            evaluate(c,xs,A,B,lambda u,v:c.ccx(u,v,tgt))
        else:
            evaluate(c,xs,A,B,lambda u,v:c.cz(u,v,phase))
    m0=([0,1,3,5],[4])
    m1=([0,1,2,4,6,7],[5,6])
    m2p=([0,1,3,4,5,7],[2,3,4])
    prods=[([0,4,5,7],[1,4,5,7]),([3,4,6],[5,6]),([6],[8])]
    lin=[0,1,2,4,6]
    term(x,*m0,a)
    term(x+[a],*m1,b)
    c.cx(a,b)
    term(x+[b],*m2p,a)
    for A,B in prods:
        term(x+[b,a],A,B,target)
    for j in lin:
        c.cx(x[j],target)
    p=c.hmr(a)
    term(x,*m0,phase=p)
    term(x+[b],*m2p,phase=p)
    g=c.hmr(b)
    term(x,*m0,phase=g)
    evaluate(c,x,*m0,lambda u,v:c.cand_compute(u,v,a,g))
    term(x+[a],*m1,phase=g)
    evaluate(c,x,*m0,lambda u,v:c.cand_erase(u,v,a,g))
    c.free_([a,b])
