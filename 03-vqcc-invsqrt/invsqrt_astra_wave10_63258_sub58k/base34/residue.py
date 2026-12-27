# SPDX-License-Identifier: Apache-2.0
"""Recover the penultimate carry from the corrected word and parity.

The six high address bits are the five folded high bits and the carry
parity. Bit 5 selects whether the second quadratic form contributes.
The two forms share the same four product signals.
"""
from core import ONE
from logic import evaluate
from polynomial import graph

@graph
def common(x0,x1,x2,x3,x4,x5,x6):
    a=(x0^x3^x6)&(x0^x6)
    b=(x1^x4^x6)&(x0^x2^x3^a)
    d=x6&(x1^x2^x4)
    e=(x0^x1^x3)&(x3^d)
    return a,b,d,e

@graph
def forms(x0,x1,x2,x3,x4,x5,x6,a,b,d,e):
    base=x0^a^d^((x0^x1^x2^a)&(x3^b))^((x1^x4)&(x2^x4^b))
    alt=x3^x4^x6^((x0^x4^x6^a^e)&(x1^x2^x3^x4))^((x2^x4)&(x3^x6))^(x4&(b^d))
    return base,alt

def rebuild(c,inputs,target):
    ws=list(inputs)
    start=len(c.ops)
    for op in common["gates"]:
        t=c.alloc()[0]
        evaluate(c,ws,op["left"],op["right"],lambda x,y:c.and_compute(x,y,t))
        ws.append(t)
    undo=c.mirror(c.ops[start:])
    def write(which,q,m=None):
        for i in forms["outputs"][which]:
            if i<len(ws):
                if m is None:c.cx(ws[i],q)
                else:c.z(ws[i],m)
            else:
                g=forms["gates"][i-len(ws)]
                evaluate(c,ws,g["left"],g["right"],
                         lambda x,y:c.ccx(x,y,q) if m is None else c.cz(x,y,m))
    write(0,target)
    f=c.alloc()[0]
    write(1,f)
    c.ccx(inputs[5],f,target)
    write(1,f,c.hmr(f))
    c.free_([f]);c.ops.extend(undo);c.free_(ws[len(inputs):])
