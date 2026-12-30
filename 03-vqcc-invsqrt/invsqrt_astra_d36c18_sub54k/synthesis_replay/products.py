# SPDX-License-Identifier: Apache-2.0
"""CaDiCaL product DAG emission and 0-Toffoli erasure of the output."""
import json
from functools import lru_cache
from core import ROOT
from logic import evaluate
@lru_cache(None)
def specs():
    return json.loads((ROOT/'analysis/products.json').read_text())

def xag(c,signals,target,part,enable=None):
    p=part['program']
    gates=p['gates']
    n=len(signals)
    used={j for g in gates for side in ('left','right') for j in g[side] if j>=n}
    wires=signals.copy()
    def prod(i,fn):
        g=gates[i-n]
        evaluate(c,wires,g['left'],g['right'],fn)
    pos=len(c.ops)
    for i in range(n,n+len(gates)):
        if i in used:
            z=c.alloc()[0]
            prod(i,lambda a,b:c.and_compute(a,b,z))
            wires.append(z)
        else:wires.append(None)
    undo=c.mirror(c.ops[pos:])
    out=target if enable is None else c.alloc()[0]
    def output(m=None):
        for i in p['outputs'][0]:
            if i<0:
                if m is None:c.x(out)
                else:c.neg(m)
            elif wires[i] is not None:
                if m is None:c.cx(wires[i],out)
                else:c.z(wires[i],m)
            elif m is None:prod(i,lambda a,b:c.ccx(a,b,out))
            else:prod(i,lambda a,b:c.cz(a,b,m))
    output()
    if enable is not None:
        c.ccx(enable,out,target)
        output(c.hmr(out))
        c.free_([out])
    c.ops.extend(undo)
    c.free_([z for z in wires[n:] if z is not None])

def low_carry(c,signals,target):
    a,b=signals[6:]
    for i,net in enumerate(specs()[2]):
        if not i&1:c.x(a)
        if not i&2:c.x(b)
        sel=c.and_compute(a,b)
        xag(c,signals[:6],target,net,sel)
        c.and_erase(a,b,sel)
        if not i&1:c.x(a)
        if not i&2:c.x(b)
