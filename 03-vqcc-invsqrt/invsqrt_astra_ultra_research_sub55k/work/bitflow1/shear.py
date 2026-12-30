# SPDX-License-Identifier: Apache-2.0
"""Specialized reversible substitution for the third hidden q18 product.

The direction (1,1,0,...) leaves both of its factors fixed. Split out
the derivative with respect to that product and absorb the original
linear form into a fresh quadratic factorization.
"""
from formulae import q18
from logic import evaluate, plain

def restore18(c,inputs,target):
    w=list(inputs)
    start=len(c.ops)
    for gate in q18['gates'][:2]:
        t=c.alloc()[0]
        evaluate(c,w,gate['left'],gate['right'],lambda a,b:c.and_compute(a,b,t))
        w.append(t)
    release=c.mirror(c.ops[start:])
    z=len(w)
    linear=[0,3,4,5]
    terms=set()
    for i in q18['outputs'][0]:
        if i<z: terms.symmetric_difference_update([(i,)])
        else:
            g=q18['gates'][i-len(inputs)]
            for a in g['left']:
                for b in g['right']:
                    terms.symmetric_difference_update([tuple(sorted({a,b}))])
    deriv=sorted(k for k in range(z) if (k,z) in terms)
    assert (z,) not in terms and {0,1}.issubset(deriv)
    terms={e for e in terms if z not in e}
    for a in linear:
        for b in deriv:
            terms.symmetric_difference_update([tuple(sorted({a,b}))])
    plain(c,target,w,sorted(terms))
    def toggle():
        g=q18['gates'][2]
        assert all((0 in e)==(1 in e) for e in [g['left'],g['right']])
        c.cx(w[0],w[1])
        evaluate(c,w,set(g['left'])-{0},set(g['right'])-{0},
                 lambda a,b:c.ccx(a,b,w[0]))
        c.cx(w[0],w[1])
    toggle()
    evaluate(c,w,linear,deriv,lambda a,b:c.ccx(a,b,target))
    toggle()
    c.ops.extend(release)
    c.free_(w[len(inputs):])
