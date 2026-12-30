# SPDX-License-Identifier: Apache-2.0
"""Astra 98 hybrid portfolio. A packet index always names the right endpoint."""
from arms96 import specs
def designs():
    a=[4,5,7,8];b=[10,12,14]
    cases={
     'H1':specs(a,20,b,seed=966),
     'H1mix':specs(a,[22,22,20,20],b,seed=966),
     'H1rev':specs(a,[20,20,22,22],b,seed=966),
     'H1safe':specs(a,22,b,seed=966),
     'H2':specs([2]+a,[22]+[20]*4,b,seed=966),
     'H2mix':specs([2]+a,[22,22,22,20,20],b,seed=966),
     'H2six':specs([3,4,6,7,9,10],[22,22]+[20]*4,[12,14],seed=969),
     'H2lite':specs([2]+a,22,b,seed=966),
     'H3':specs(a,20,[10,12],True,966),
     'H3mix':specs(a,[22,22,20,20],[10,12],True,966),
     'H3safe':specs(a,22,[10,12],True,966),
     'H4':specs([3,4,6],[22,22,20],[8,10,12,14],seed=964),
     'H4full':specs([3,4,6],20,[8,10,12,14],seed=964),
     'H4safe':specs([3,4,6],22,[8,10,12,14],seed=964),
     'H5':specs(a+[10],[22,22,20,20,18],[12,14],seed=966),
     'H5pair':specs([6,8],18,b,seed=966),
     'H5six':specs([3,4,6,8],[20,20,18,18],b,seed=966),
    }
    # Link 3 retains the low eight syndrome bits. Both following links use ten.
    cfg=specs(a,20,b,seed=966)
    cfg['batches'][3]=22
    cfg['chains'][0].update(start=2,first_k=8)
    cfg['projected_ccx']-=33
    cases['H2B3']=cfg
    # Decrease just the second transition rank on one or both two-link islands.
    for which in ('left','right','both'):
        cfg=specs(a,22,b,seed=966)
        for i,k in enumerate([5,8]):
            if which=='both' or which==('left','right')[i]:
                cfg['chains'][i].update(mode=20,first_k=8)
                cfg['batches'][k]=20
                cfg['projected_ccx']-=10
        cases['H1'+which]=cfg
    return cases
if __name__=='__main__':
    for name,c in designs().items():print(name,c['projected_ccx'])

