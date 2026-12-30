# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""Six products recover the second correction carry.
The conditioning bit s is U7. Before this table, XOR s into input x3.
Evaluate F(x) XOR ((1 XOR s) AND G(x)) on the transformed coordinates.
"""
from core import ONE
from logic import evaluate
from polynomial import graph

@graph
def carry_pair(x0,x1,x2,x3,x4,x6):
    a=(x0^x1)&x3
    b=(x1^x2)&(x4^a)
    d=(x2^x6)&(x1^x2^a)
    base=x1^x3^a^d^((x1^x2^x3^x4^x6^a)&(x1^x3^b))
    e=(x2^x3^x6^a^b)&(x1^x2^x6^d)
    return base,x2^x4^x6^a^b^e

def rebuild(c,inputs,target):
    # The first three temporary products are used in both cofactors.
    xs=inputs[:5]+[inputs[6]]
    s=inputs[5]
    gates=carry_pair['gates']
    def term(j,fn):
        g=gates[j]
        evaluate(c,xs,g['left'],g['right'],fn)
    def place(j):
        t=c.alloc()[0]
        term(j,lambda a,b:c.and_compute(a,b,t))
        xs.append(t)
    c.cx(s,xs[3])
    pos=len(c.ops)
    for j in (0,1,2):place(j)
    release=c.mirror(c.ops[pos:])
    c.xor(target,xs[1],xs[3],xs[6],xs[8])
    term(3,lambda a,b:c.ccx(a,b,target))
    xs.append(None)
    pos=len(c.ops)
    place(4)
    c.xor(xs[10],xs[2],xs[4],xs[5],xs[6],xs[7])
    clear=c.mirror(c.ops[pos:])
    c.x(s);c.ccx(s,xs[10],target);c.x(s)
    c.ops.extend(clear)
    c.free_([xs[10]])
    c.ops.extend(release)
    c.free_(xs[6:9])
    c.cx(s,xs[3])
