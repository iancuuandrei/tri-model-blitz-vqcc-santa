# SPDX-License-Identifier: Apache-2.0
"""Share three base products with the selected carry difference.

The base is res_f0 from the wave 6 fusion revision. The three-product
difference was synthesized on the 55 selected addresses for bias -3.
"""
from core import ONE
from logic import evaluate
from polynomial import graph

@graph
def carry_pair(x0,x1,x2,x3,x4,x6):
    a=x3&(x0^x6)
    b=(x1^x4^x6)&(x6^x2^x3^a)
    d=(x1^x3^x4^x6)&(x2^x3^x4^x6)
    base=x3^b^d^((x3^x4)&(x6^b))
    e=(x1^x3^x6)&(x2^x4^b)
    f=(x1^x3^x4^e)&(x6^a^b)
    g=(x0^x1^x2^a^d)&(x6^a^b^f)
    return base,e^g

def rebuild(c,inputs,target):
    # Accumulate the fourth base product and the last difference
    # product directly, using the five remaining clean lines.
    xs=inputs[:5]+[inputs[6]]
    gates=carry_pair['gates']
    def term(j,fn):
        g=gates[j]
        evaluate(c,xs,g['left'],g['right'],fn)
    start=len(c.ops)
    for j in (0,1,2):
        t=c.alloc()[0]
        term(j,lambda a,b:c.and_compute(a,b,t))
        xs.append(t)
    release=c.mirror(c.ops[start:])
    c.xor(target,xs[3],xs[7],xs[8])
    term(3,lambda a,b:c.ccx(a,b,target))
    xs.append(None)
    e,f=c.alloc(2)
    xs.extend([e,f])
    term(4,lambda a,b:c.and_compute(a,b,e))
    term(5,lambda a,b:c.and_compute(a,b,f))
    # Overwrite e by e XOR g. The last product never reads e.
    term(6,lambda a,b:c.ccx(a,b,e))
    c.ccx(inputs[5],e,target)
    m=c.hmr(e)
    for j in (4,6):term(j,lambda a,b:c.cz(a,b,m))
    # f still needs the old e, now only on the active half.
    b=c.hmr(f)
    term(4,lambda u,v:c.cand_compute(u,v,e,b))
    term(5,lambda u,v:c.cz(u,v,b))
    term(4,lambda u,v:c.cand_erase(u,v,e,b))
    c.free_([e,f])
    c.ops.extend(release)
    c.free_(xs[6:9])
