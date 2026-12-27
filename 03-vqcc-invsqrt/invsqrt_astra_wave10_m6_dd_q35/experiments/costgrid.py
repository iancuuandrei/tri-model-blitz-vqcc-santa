# SPDX-License-Identifier: Apache-2.0
from oracle import *
from core import *
import lift
from polynomial_dd import plan
from predict import domain,synth
from itertools import product
def grid(spec):
    m=spec['s'][0];L=spec['L']
    D=domain(spec);B=int((D[1]-D[0]).max()).bit_length()
    best=[]
    for mid in [10]:
        try:
            cuts=[L,mid,B] if mid else [L,B]
            pred=[[synth(spec,D,a,b,j) for j in (0,1)] for a,b in zip(cuts,cuts[1:])]
            if not all(all(x) for x in pred):print('infeasible',m,L,mid);continue
            s=dict(spec,pred=pred)
            c=Tape(29+m);P=list(range(26-m));c.alloc(8)
            U=lift.emit(c,P,s)
            summary=c.summary()
            cost=sum(f+r for *_,f,r in summary)
            print('price',m,L,mid,cost,[(k,f+r) for k,_,_,f,r in summary],flush=True)
            best.append((cost,mid))
        except Exception as e:print('error',m,L,mid,type(e),str(e)[:75],flush=True)
    return min(best) if best else None
if __name__=='__main__':
    for m in (7,6):
        cfg=correction(m)[0]
        print('best',grid(cfg))
    cfg=derive(6,7,1,8)
    cfg['terms'][1]=cfg['terms'].get(1,0)-1;cfg['bias']+=6
    print('best',grid(cfg))
