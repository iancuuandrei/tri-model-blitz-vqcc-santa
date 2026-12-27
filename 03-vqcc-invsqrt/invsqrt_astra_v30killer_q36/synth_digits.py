# SPDX-License-Identifier: Apache-2.0
"""Synthesize dependent signs and non-restoring division frames from the arithmetic interval."""
from digit_search import patterns,work,CP,synth,compact
from core import *
import json,itertools
from prefix import anf
from logic import factors

def price(name,cols,target,budget,zero,start,limit,solver='cadical195'):
    for cost in range(start,start+2):
        for r in dict.fromkeys([budget,min(cost-1,budget+int(zero)),None]):
            p=synth(cols,target,cost,limit=limit,internal=r,seed=solver)
            if p is None:continue
            sch=(CP.schedule_acc if zero else CP.schedule)(p,len(cols),budget)
            if sch:return (sch[0],p)
    return 99,None

def make():
    s=patterns()
    out={}
    for name,ns,target,budget,zero,start in work():
        if name in ['16','15','14']:
            p=synth([s[n] for n in ns],target,3,limit=250000,internal=2)
            assert p;out[name]=dict(inputs=ns,**p)
            continue
        if name not in ['y5','y6']:continue
        for seq,lim,sv in [(ns,120000,'cadical195'),(ns[::-1],120000,'cadical153'),(ns,200000,'glucose4')]:
            k,p=price(name,[s[o] for o in seq],target,budget,zero,start,lim,sv)
            if p:
                out[name]=dict(inputs=seq,**p)
                print(name,k,p,flush=True)
                break
            print('miss',name,seq,sv,flush=True)
        (ROOT/'tmp'/'best.json').write_text(json.dumps(out))
    return out

if __name__=='__main__':make()

