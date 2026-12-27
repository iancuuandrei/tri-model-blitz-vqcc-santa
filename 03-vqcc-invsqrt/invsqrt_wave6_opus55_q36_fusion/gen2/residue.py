# SPDX-License-Identifier: Apache-2.0
"""A two-cofactor lower carry with five clean auxiliaries.
All local products remain available at the time of each X measurement.
"""
from core import *
from logic import evaluate
from functools import lru_cache
import json

@lru_cache(None)
def parts():
    from polynomial import graph
    from formulae import cofactor0,cofactor1
    out=[]
    for fn in (cofactor0,cofactor1):
        p=graph(fn)
        nn=len(p['inputs'])
        products=[(o['left'],o['right']) for o in p['gates']]
        # The final two quadratic terms accumulate into the output.
        end=nn+len(products)-2
        assert p['outputs'][0][-2:]==[end,end+1]
        out.append(dict(hidden=products[:-2],linear=p['outputs'][0][:-2],products=products[-2:]))
    return out

def rebuild(c,inputs,target):
    import os
    if os.environ.get("RES_MODE","d")=="d":
        return rebuild_d(c,inputs,target)
    return rebuild_cofactors(c,inputs,target)

def rebuild_d(c,inputs,target):
    """target (zero) ^= f0(x) XOR x5 AND d(x): f0 straight into the target,
    d on a temporary that is measured away while its factors are live."""
    from program import via
    from formulae import res_f0,res_d
    ws=[inputs[i] for i in (0,1,2,3,4,6)]
    sel=inputs[5]
    via(c,ws,target,res_f0)
    p=res_d
    n=len(ws)
    gates=p['gates']
    outs=p['outputs'][0]
    internal={i for g in gates for i in g['left']+g['right'] if i>=n}
    vals=list(ws)
    made=[]
    for k,g in enumerate(gates):
        if n+k in internal:
            t=c.alloc()[0]
            evaluate(c,vals,g['left'],g['right'],lambda x,y:c.and_compute(x,y,t))
            vals.append(t);made.append((g,t))
        else:
            vals.append(None)
    f=c.alloc()[0]
    def eval_out(m=None):
        for i in outs:
            if i<0:
                if m is None:c.x(f)
                else:c.neg(m)
            elif i<n or i in internal:
                if m is None:c.cx(vals[i],f)
                else:c.z(vals[i],m)
            else:
                g=gates[i-n]
                evaluate(c,vals,g['left'],g['right'],lambda x,y:c.ccx(x,y,f) if m is None else c.cz(x,y,m))
    eval_out()
    c.ccx(sel,f,target)
    m=c.hmr(f);eval_out(m)
    c.free_([f])
    for g,t in reversed(made):
        k=vals.index(t)
        evaluate(c,vals[:k],g['left'],g['right'],lambda x,y:c.and_erase(x,y,t))

def rebuild_cofactors(c,inputs,target):
    # The selector is the bit immediately below the folded high limb.
    for j,p in enumerate(parts()):
        ws=list(inputs)
        start=len(c.ops)
        for a,b in p['hidden']:
            t=c.alloc()[0]
            evaluate(c,ws,a,b,lambda x,y:c.and_compute(x,y,t))
            ws.append(t)
        undo=c.mirror(c.ops[start:])
        f=c.alloc()[0]
        def eval_out(m=None):
            for i in p['linear']:
                if m is None:c.xor(f,ONE if i<0 else ws[i])
                elif i<0:c.neg(m)
                else:c.z(ws[i],m)
            for a,b in p['products']:
                evaluate(c,ws,a,b,lambda x,y:c.ccx(x,y,f) if m is None else c.cz(x,y,m))
        eval_out()
        if j==0:c.x(inputs[5])
        c.ccx(inputs[5],f,target)
        if j==0:c.x(inputs[5])
        m=c.hmr(f);eval_out(m)
        c.free_([f]);c.ops.extend(undo);c.free_(ws[len(inputs):])
