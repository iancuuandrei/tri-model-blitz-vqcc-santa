# SPDX-License-Identifier: Apache-2.0
"""Continue with bounded damping for 156 additional steps. Independent LM-only continuation with matched, fixed regularization.
Measure retracted candidates without feeding rotations back to the trust solve."""
from lm119 import *
def trust(p,rec):
    tag=rec['tag']+'_extra'
    j=restore(p,rec);solver=Reduced(j,mu=.00012,cg=84)
    t0=clock()
    trace=[];best=(True,float('inf'))
    solver.lm.lam_penalty=rec['eta']
    solver.lm.eps=6e-6
    j.eta=rec['eta']
    count=0
    for i in range(13):
        for k in range(12):
            solver.step()
            count+=1
            solver.lm.mu=min(solver.lm.mu,.00055)
        saved=j.x.clone()
        u,w,o,m=j.correct(spin=120,n=440)
        m.update(lm=solver.ok,prior_steps=rec['it']+rec['prior_steps'],attempts=count,mu=solver.lm.mu)
        log('cycle',tag=tag,i=i,elapsed=clock()-t0,**m,**stats())
        trace.append(m)
        key=m['lambda_eff']>=47.,m['e2_mHa']
        if key<best:
            best=key;marked=i
            j.export('checkpoints/'+tag+'.npz',u,w,o)
        j.x=saved
        if key[0]==False and key[1]<=16.48:break
        if Path('halt').exists():break
        assert peak()<850000000
    return publish(j,tag,trace,marked,t0)
if __name__=='__main__':
    start()
    try:trust(Problem(),json.loads(next(Path('checkpoints').glob('*_trust.json')).read_text()))
    finally:finish()


