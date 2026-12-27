# SPDX-License-Identifier: Apache-2.0
"""Emission of small SAT straight-line programs or factored affine cofactors."""
from core import *
from logic import plain,evaluate
import scheduler as CP
from functools import lru_cache
from contextlib import contextmanager
import json

@lru_cache(None)
def tables():
    return json.loads((ROOT/'analysis'/'networks.json').read_text())
def program(nm):return tables()[nm]
def via(c,inputs,target,prog,borrow=(),initial_zero=True):
    if 'cuts' in prog:
        emit_cuts(c,inputs,target,prog['cuts'])
        return
    if initial_zero:
        sc=CP.schedule_acc(prog,len(inputs),len(c.free))
        if sc:return CP.emit_acc(c,prog,inputs,[target],len(c.free),sc)
    sc=CP.schedule(prog,len(inputs),len(c.free))
    if sc:return CP.emit(c,prog,inputs,[target],len(c.free),sc)
    from sharpen import cubic
    if len(prog['gates'])==2 and cubic(c,inputs,target,prog):return
    assert len(prog['gates'])==2 and borrow
    p,q=prog['gates']
    n=len(inputs)
    assert n in q['right'] and n not in q['left'] and n+1 in prog['outputs'][0] and n not in prog['outputs'][0]
    h=borrow[0]
    evaluate(c,inputs,p['left'],p['right'],lambda x,y:c.ccx(x,y,h))
    evaluate(c,inputs+[h],q['left'],q['right'],lambda x,y:c.ccx(x,y,target))
    evaluate(c,inputs,p['left'],p['right'],lambda x,y:c.ccx(x,y,h))
    evaluate(c,inputs+[h],q['left'],[n],lambda x,y:c.ccx(x,y,target))
    for j in prog['outputs'][0]:
        if j<n:c.xor(target,ONE if j==-1 else inputs[j])

@contextmanager
def control(c,ws,selection):
    (j,*rest),inv=selection
    a=ws[j]
    for k in rest:c.cx(ws[k],a)
    if inv:c.x(a)
    yield a
    if inv:c.x(a)
    for k in rest:c.cx(ws[k],a)

def emit_cuts(c,ws,t,cuts):
    from compose import compose
    compose(c,ws,t,cuts)
