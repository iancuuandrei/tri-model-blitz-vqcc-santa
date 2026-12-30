# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import math, json, sys, os
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from grids import arms
def price(shape):
    r,b,c=map(int,shape.split('_'))
    model=SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    o,i=model.outer_state_prep_qubit_cost(),model.inner_state_prep_qubit_cost()
    q=int(o['persistent']+i['persistent'])+35+max(int(o['temporary']),int(i['temporary']),128-(76+r*b-1).bit_length()-35)
    t=int(model.outer_state_prep()+model.inner_state_prep()+model.givens_rotations())
    return q,t
if __name__=='__main__':
    out={}
    for tag,(shape,m) in arms.items():
        q,t=price(shape)
        def cutoff(goal,lam):return (goal/(q*lam)-t)*.5
        row=dict(Q=q,T_nl=t,assumed_lambda=46.93,thresholds={str(g):cutoff(g,46.93) for g in (255352138.89,250000000,243730000)})
        if shape.startswith('11'):
            # These are conditional substitutions from measured pair costs, not compiled families.
            def test(kind,v):
                return json.loads(Path(f'probe/m{v}_{kind}.json').read_text())['summary']['ccx']
            optimistic=278+sum(270 if v==30 else test('shared',v) for v in m[1:])
            independent=278+sum(270 if v==30 else test('independent',v) for v in m[:-1])
            shared=278+sum(270 if v==30 else test('shared',v) for v in m[:-1])
            row.update({name:dict(ccx=n,walk=46.93*q*(t+2*n)) for name,n in [('quote',optimistic),('independent',independent),('shared',shared)]})
        out[tag]=row
        print(tag,row)
    Path('projections.json').write_text(json.dumps(dict(status='PROJECTED',estimates=out),indent=2))
