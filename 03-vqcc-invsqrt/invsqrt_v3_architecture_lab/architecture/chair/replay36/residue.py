# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
"""An affine cofactor shared between the low carry and the two lift signs."""
from core import ONE
from polynomial import graph
from logic import evaluate

@graph
def carry_pair(x0,x1,x2,x3,x4,x5):
    a=(x0^x2)&x3
    b=(x1^x2^x4)&(x1^x2^x3^a)
    z=x4&b
    base=1^x4^b^z^((x3^x4^x5)&(x2^x3^x4^b))
    e=(x2^x3^x4^x5^b)&(x1^x3^x4^a^z)
    return base,1^x2^e

def rebuild(c,inputs,target,high):
    # The six inputs above use U7 as the common offset for x2..x4.
    # On entry five spare wires are available in addition to the target.
    # Retain base on the future high sign. It costs no new product to use it.
    xs=inputs[:5]+[inputs[6]]
    s=inputs[5]
    c.reclaim(high)
    a,b,z=c.alloc(3)
    a0=len(c.ops)
    for i in (2,3,4):c.cx(s,xs[i])
    gates=carry_pair['gates']
    def term(j,tgt):
        g=gates[j]
        evaluate(c,xs,g['left'],g['right'],lambda x,y:c.and_compute(x,y,tgt))
    for j,w in enumerate((a,b,z)):
        term(j,w)
        xs.append(w)
    base=high[1]
    term(3,base)
    c.xor(base,ONE,xs[4],b,z)
    clear=c.mirror(c.ops[a0:])
    xs.append(base)
    prep=len(c.ops)
    term(4,high[0])
    c.xor(high[0],ONE,xs[2])
    unprep=c.mirror(c.ops[prep:])
    c.cx(base,target)
    c.x(s); c.ccx(s,high[0],target); c.x(s)
    c.ops.extend(unprep)
    # h0 depends on both base and the completed c1. The original x2 and
    # x3 are the stored coordinates XOR U7. The same holds for x4.
    V=xs[:6]+[target,base,s]
    evaluate(c,V,[3,5,6,8],[2,5,7,8],lambda x,y:c.and_compute(x,y,high[0]))
    c.xor(high[0],xs[4],s,xs[5],target)
    c.ops.extend(clear)
    c.free_([a,b,z])
    evaluate(c,V,[4],[5,6],lambda x,y:c.and_compute(x,y,high[1]))
    c.xor(high[1],xs[4],xs[5],target)
