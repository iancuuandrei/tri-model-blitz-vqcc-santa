# SPDX-License-Identifier: Apache-2.0
"""Successive carry lifting via short parity predictors. No per-input corrections."""
from core import *
from logic import plain
from functools import lru_cache
import json

from lift import addpoly,low
def step(c,P,old,row):
    A,B,s=[row[k] for k in ['A','B','s']]
    c.tag('LIFT_'+str(A))
    nxt=c.alloc()[0]
    plus(c,[],P[A-1:B-1]+[nxt],old)
    # The output bit U_A is known after this increment. Remaining
    # adjustment q-c_A is even. Operate on columns A+1 .. B.
    W=P[A-s-1:A-1]+[old]
    high=P[B-1:]
    c.flip(W)
    addpoly(c,high,W+P[A:B-1]+[nxt],row['terms'],row['bias'])
    c.flip(W)
    addpoly(c,high,W,row['terms'],row['bias'])
    return nxt

def recreate(c,P,old,new,row,first):
    # To extract just the top bit of U - D - (P_A << s), compute
    # the whole sum and delete every top-target XOR from its inverse.
    A,B,s=[row[k] for k in ['A','B','s']]
    W=P[A-s-1:B-1]+[new]
    high=P[B-1:]
    if not first:c.cx(P[A-1],old)
    start=len(c.ops)
    c.flip(W)
    terms={int(i):v for i,v in row['terms'].items()}
    terms[1<<len(high)]=1<<s
    addpoly(c,high+[old],W,terms,row['bias'])
    c.flip(W)
    inv=c.rev(c.ops[start:])
    for o in inv:
        if o[0]=='X' and o[1]==new or o[0]=='CX' and o[2]==new or o[0]=='CCX' and o[3]==new:continue
        if o[0] in ('CZ','ANDC','ANDE','CANDC','CANDE'):assert new not in o[1:3]
        c.ops.append(o)
    if not first:c.cx(P[A-1],old)

def emit(c,P,spec):
    c0=low(c,P,spec)
    tags=[c0]
    for pre,post in spec['pred']:tags.append(step(c,P,tags[-1],pre))
    c.tag('LIFT_TOP')
    B=spec['pred'][-1][0]['B']
    plus(c,[],P[B-1:],tags[-1])
    c.cx(P[spec['L']-1],c0)
    for i in reversed(range(len(tags)-1)):
        c.tag('REC_'+str(spec['pred'][i][1]['B']))
        c.erase_later(tags[i+1],lambda:recreate(c,P,tags[i],tags[i+1],spec['pred'][i][1],i==0))
    return [c0]+P

