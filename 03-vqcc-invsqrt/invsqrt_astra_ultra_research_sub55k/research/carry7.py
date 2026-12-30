# SPDX-License-Identifier: Apache-2.0
"""Seven-product recovery of the carry on the entire admissible corrected range.
The sign and the three low quotient bits are not controls of this decoder."""
from core import ONE
from logic import evaluate
from polynomial import graph

@graph
def carry_pair(x0,x1,x2,x3,x4,x6):
    a=(x0^x1)&x3
    b=(x1^x3^x6)&(x1^x2^a)
    d=(x3^x4)&(x2^x3^b)
    base=x3^x4^b^d^((x1^x2)&(x1^x6))
    e=(x1^x2^x4)&(x0^x2^a)
    v=x1^x4^x6^e
    f=(x1^x2^x3^x4^x6)&v
    return base,x1^x3^x6^b^d^v^f

def rebuild(c,inputs,target):
    # Three internal gates serve the base and the difference. Accumulate
    # product four directly and hold the final two controls until the end.
    xs=inputs[:5]+[inputs[6]]
    gates=carry_pair['gates']
    def term(j,fn):
        g=gates[j]
        evaluate(c,xs,g['left'],g['right'],fn)
    def place(j):
        t=c.alloc()[0]
        term(j,lambda a,b:c.and_compute(a,b,t))
        xs.append(t)
    a=len(c.ops)
    for j in (0,1,2):place(j)
    release=c.mirror(c.ops[a:])
    c.xor(target,xs[3],xs[4],xs[7],xs[8])
    term(3,lambda a,b:c.ccx(a,b,target))
    xs.append(None)
    a=len(c.ops)
    place(4)
    place(5)
    # x1 and x6 appear twice and cancel in the derivative.
    c.xor(xs[11],xs[3],xs[4],xs[7],xs[8],xs[10])
    clear=c.mirror(c.ops[a:])
    c.ccx(inputs[5],xs[11],target)
    c.ops.extend(clear)
    c.free_(xs[10:12])
    c.ops.extend(release)
    c.free_(xs[6:9])
