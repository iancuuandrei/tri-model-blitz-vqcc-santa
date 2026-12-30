# SPDX-License-Identifier: Apache-2.0
"""Deeper freezing schedules on eigenvalue-weighted six-bit splits."""
from one88 import *
def stage(c):
    H=np.load('hprime_submission_base_11_127_'+str(c)+'.npy')
    prev=read('subspace.json')['eigen'][str(c)]['candidates']
    best=min(prev,key=lambda r:r['polished'])
    t=np.load(best['archive'])['t']
    m=One(H,t,6)
    res=[]
    for j,(waves,inner,conf) in enumerate([(54,35,.23),(41,30,.69),(65,42,.49)]):
        q,trace=m.shl(waves,inner,conf)
        q,seq=m.polish(q,27,seed=610+j)
        q=q.astype('u1')
        f=f'six_refine_{c}_{j}.npz';np.savez(f,t=t,q=q)
        v=dm.h1_thc_reconstruction_error(decode(q,t,6),H,np.zeros_like(H),0.,113,np.zeros((1,1)),np.zeros((1,1,76,76)))*1000
        assert abs(v-seq[-1])<1e-7
        out=dict(c=c,waves=waves,inner=inner,confidence=conf,shl=seq[0],polished=v,trace=seq,archive=f,sha=sha(f))
        res.append(out)
        dump(f'six_refine_{c}.json',res)
        print(c,j,v,flush=True)
        if v<19.99:break
if __name__=='__main__':
    for c in (42,37):stage(c)
