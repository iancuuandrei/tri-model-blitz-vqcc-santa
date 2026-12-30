# SPDX-License-Identifier: Apache-2.0
"""Continue the most competitive constrained endpoint with adaptive penalty.
Each saved endpoint is self-contained and can be resumed on its own."""
from refine119 import *
def extend(p,rec,rounds,name):
    tag=rec['tag']+'_'+name
    if Path('checkpoints/'+tag+'.json').exists():return json.loads(Path('checkpoints/'+tag+'.json').read_text())
    job=restore(p,rec)
    zero=clock()
    trace=[]
    job.eta=3.0e-6
    best=(True,float('inf'))
    for i in range(rounds):
        job.eps=max(5e-6,1.9e-5*(.84**i))
        if i%5==4:
            u,w=job.state()
            wnew=covariance(u,w,job.c,p.target,4)
            job.replace(.973*w+.027*wnew)
        job.solve(460)
        u,w,o,m=job.correct(spin=120,n=440)
        m['prior_steps']=rec['it']+rec.get('prior_steps',0)
        trace.append(m)
        log('cycle',tag=tag,i=i,elapsed=clock()-zero,**m,**stats())
        key=m['lambda_eff']>=47.,m['e2_mHa']
        if key<best:
            best=key
            job.export('checkpoints/'+tag+'.npz',u,w,o)
            marked=i
        job.eta=float(np.clip(job.eta*np.clip(1+(m['lambda_eff']-46.985)*10,.60,1.7),3.e-7,1.0e-5))
        assert peak()<850000000
        if key[0]==False and key[1]<=16.48:break
        if Path('halt').exists():break
    return publish(job,tag,trace,marked,zero)
def main():
    p=Problem()
    best=min((json.loads(f.read_text()) for f in Path('checkpoints').glob('*K74*deep*refined.json')),key=lambda x:x['e2_mHa'])
    extend(p,best,15,'long')
if __name__=='__main__':
    start()
    try:main()
    finally:finish()
