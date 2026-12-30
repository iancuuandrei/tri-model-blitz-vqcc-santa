# SPDX-License-Identifier: Apache-2.0
"""Continue for a matched-penalty slope check beyond 44 reduced LM steps."""
from lm119 import *
def settle(p,rec,rounds,name):
    tag=rec['tag']+'_'+name
    job=restore(p,rec)
    zero=clock()
    trace=[]
    best=(True,float('inf'))
    job.eta=2.15e-6
    job.eps=6e-6
    for i in range(rounds):
        job.solve(615)
        u,w,o,m=job.correct(spin=110,n=440)
        m['prior_steps']=rec['it']+rec['prior_steps']
        trace.append(m)
        log('cycle',tag=tag,i=i,elapsed=clock()-zero,**m,**stats())
        key=m['lambda_eff']>=47.,m['e2_mHa']
        if key<best:
            best=key
            job.export('checkpoints/'+tag+'.npz',u,w,o)
            marked=i
        assert peak()<850000000
        if not key[0] and key[1]<=16.48:break
        if m['lambda_eff']>46.997:job.eta*=1.08
        elif m['lambda_eff']<46.975:job.eta*=.92
        if Path('halt').exists():break
    return publish(job,tag,trace,marked,zero)
if __name__=='__main__':
    start()
    try:
        p=Problem()
        rec=json.loads(next(Path('checkpoints').glob('*_long_lm.json')).read_text())
        settle(p,rec,18,'settled')
    finally:finish()

