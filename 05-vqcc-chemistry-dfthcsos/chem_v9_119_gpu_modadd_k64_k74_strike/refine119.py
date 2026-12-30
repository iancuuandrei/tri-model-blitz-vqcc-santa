# SPDX-License-Identifier: Apache-2.0
"""Continue strongest full-precision fit. Probe both neighboring MSB shifts
per edge after optimizing base angles. Acceptance uses the full tensor."""
from projected import *
def restore(p,rec):
    file=ROOT/'checkpoints'/(rec['tag']+'.npz')
    r,k,mode,src=rec['tag'].split('_')[:4]
    r,K=int(r),int(k[1:])
    s=seed(r,K,mode,src,rec['tag'].endswith('_v3'))
    assert sha(file)==rec['sha256']
    z=payload(file)
    s['P']=z['P'];s['w']=z['W']
    a=z['alpha']
    assert np.array_equal(s['pi'],z['pi_map']) and np.array_equal(s['donor'],z['donor'])
    s['tb']=np.vstack(((z['B']+a[z['donor'],None,:]).reshape(-1,75),z['free4']))[s['slot']]
    s.update(source=str(file),source_sha256=rec['sha256'])
    job=Positive(p,s)
    assert np.max(abs(job.state()[0]-z['U']))<1e-12
    return job
def probe(job,mode):
    job.eta=0.
    job.anchor()
    job.active.fill_(1)
    f,g=job.fg(job.x)
    ga=job.split(g)[1]
    # Directional derivative is independent of the metric.
    step=2*np.pi/2**int(mode[-1])
    # Compute the unfloored diagonal for every legal one-tick candidate.
    job.anchor()
    h=1/job.diaga
    job.active.zero_()
    pred=.5*h*step**2-ga.abs()*step
    order=pred.flatten().argsort()
    count=int((pred<0).sum())
    orig=float(f)
    changed=0
    m=count
    while m:
        trial=job.x.clone()
        a=job.split(trial)[1]
        idx=order[:m]
        a.flatten()[idx]-=ga.flatten()[idx].sign()*step
        if float(job.fg(trial)[0])<orig:
            job.x=trial
            changed=m
            break
        m//=2
    log('msb_neighbors',shape=job.r,K=job.s['K'],mode=mode,screened=2*75*int((job.mat.abs().sum(0)>0).sum()),
        predicted=count,accepted=changed)
    return changed

def one(p,rec,depth=0):
    tag=rec['tag']+'_refined'
    if Path('checkpoints/'+tag+'.json').exists():return
    zero=clock()
    job=restore(p,rec)
    trace=[]
    mode=job.s['mode']
    if not depth:
        probe(job,mode)
        schedule=[(1.0e-5,145),(0.,120)]
    else:
        schedule=[(1.0e-5,260),(6.e-6,295),(4.e-6,300),(4.e-6,300),(8.e-6,250),(1.2e-5,250),(2.2e-5,270),(0.,200)]
    best=(True,float('inf'))
    for i,(eta,steps) in enumerate(schedule):
        job.eta=eta
        job.eps=2e-5
        if i==0 and depth:
            u,w=job.state()
            wnew=covariance(u,w,job.c,p.target,6)
            job.replace(.90*w+.10*wnew)
        if eta:job.solve(steps)
        else:job.polish(steps)
        u,w,o,m=job.correct(spin=80,n=340)
        m['prior_steps']=rec['it']
        trace.append(m)
        log('cycle',tag=tag,i=i,elapsed=clock()-zero,**m,**stats())
        key=m['lambda_eff']>=47.,m['e2_mHa']
        if key<best:
            best=key
            job.export('checkpoints/'+tag+'.npz',u,w,o)
            marked=i
        assert peak()<850000000
    publish(job,tag,trace,marked,zero)
def main():
    p=Problem()
    for r in (15,24):
        for mode in ('perbank','affine'):
            if r==24 and mode=='affine':continue
            files=list(Path('checkpoints').glob(f'{r}_K74_{mode}_deep*.json'))
            records=[json.loads(f.read_text()) for f in files if 'refined' not in f.stem]
            one(p,min(records,key=lambda a:a['e2_mHa']),1)
            flush()
    for file in sorted(Path('checkpoints').glob('*_msb*_v3.json')):
        one(p,json.loads(file.read_text()))
        flush()
if __name__=='__main__':
    start()
    try:main()
    finally:finish()


