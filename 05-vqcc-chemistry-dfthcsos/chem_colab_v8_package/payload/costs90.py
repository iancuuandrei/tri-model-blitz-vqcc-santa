# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Shape arithmetic from the official preparation model. No circuit or score is asserted."""
import math,json
from readback import dm,HERE,digest
from dfthcsos.scoreinfra import costs_prepare as cp
def resource(r,b,c):
    model=cp.SpinFreeData_V1(R=r,B=b,C=c,N=76,chi=10,beta=7)
    a=76+r*b
    sel=math.ceil(math.log2(a))
    o,i=model.outer_state_prep_qubit_cost(),model.inner_state_prep_qubit_cost()
    p=int(o['persistent']+i['persistent'])
    temp=max(int(o['temporary']),int(i['temporary']))
    q=p+35+max(temp,128-sel-35)
    outer,inner,givens=map(int,(model.outer_state_prep(),model.inner_state_prep(),model.givens_rotations()))
    return dict(shape=[r,b,c],Q=q,A=a,H16=(a+15)//16,T_nl=outer+inner+givens,outer=outer,inner=inner,givens=givens,J=5,chi=10,assumed_max_width=128)
if __name__=='__main__':
    pin=digest(cp.__file__)
    assert pin=='7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da'
    rows=[resource(r,127,c) for r,c in [(10,43),(9,48),(9,45),(11,36),(11,37)]]
    (HERE/'results'/'costs.json').write_text(json.dumps(dict(model_sha256=pin,rows=rows),indent=2)+'\n')
    print(rows)

