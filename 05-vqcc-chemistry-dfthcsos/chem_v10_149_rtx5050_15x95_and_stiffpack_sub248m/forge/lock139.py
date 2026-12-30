# SPDX-License-Identifier: Apache-2.0
# Adaptation of #113 v9_lock.run for arbitrary seeds, local snapshots and a fixed suffix.
from guard135 import start135,release135
start135()
from v9_lock import *
def run135(tag):
    p=Problem()
    start_time=clock()
    src=ROOT/'inputs'/f'{tag}.npz'
    prefix=tag=='D24_k2'
    stages,steps=(300,180) if tag=="15_95_29" else (280,160)
    with np.load(src) as z:
        w=z['W']
        if prefix:
            ed=z['edges']
            vals=z['x'][N:]
            assert set(z['locked'])=={11,12,13,14}
            u=dm.reconstruct_u_vectors(vals/64,ed).reshape(*w.shape[:2],N)
            fixed=vals[:,55:]*STEP
            assert np.array_equal(vals[:,55:],np.rint(vals[:,55:]))
        else:
            u,o=z['U'],z['H2_I']
            f=ROOT/'runs'/f'{tag}.tree.json'
            ed=np.array(json.loads(f.read_text())['edges']) if f.exists() else select(u,w,o,p,tag)
    flush()
    job=Lock(p,ed,u,w,beta=1.5e-6)
    if prefix:
        job.x=job.join(gpu(vals*STEP),gpu(w))
        job.active[:,55:]=False
    n=int(job.active.sum())
    counts=np.rint(np.geomspace(15,n,stages)).astype(int)
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    assert counts[-1]==n
    resume=ROOT/'runs'/f'{tag}.npz'
    first=1
    if resume.exists():
        with np.load(resume) as z:
            assert np.array_equal(ed,z['edges'])
            job.x=job.join(gpu(z['theta']),gpu(z['w']))
            job.active=gpu(z['active'],t.bool)
            first=int(z['stage'])+1
    else:log('input',tag=tag,sha256=sha(src),**job.measure(),**stats())
    for j in range(first,stages+1):
        target=int(counts[j-1])
        job.lock(target+job.nu-n,j)
        if prefix:
            # lock() counts already-frozen angles. Normalize its guide rate
            # to the fraction of previously free prefix angles, as in full jobs.
            def rate(x):return min(.078,max(.00045,.004*(x/.02)**.74))
            job.guide*=rate(target/n)/rate((target+job.nu-n)/job.nu)
        budget=steps if target<n*.12 else int(.85*steps)
        job.solve(budget if j<stages else 480)
        if j in [1,stages//6,stages//3,stages//2,2*stages//3,4*stages//5,9*stages//10,stages-1]:
            job.polish(4,72)
        assert int(job.active.sum())==n-target
        if prefix:assert np.array_equal(job.state()[0][:,55:],fixed)
        if j%10==0 or j in (1,stages):
            job.checkpoint(tag,j)
            rec=job.measure()
            log('lock',tag=tag,j=j,locked=target,elapsed=clock()-start_time,it=job.it,lm=job.lm,evals=job.evals,**rec,**stats())
            if j%50==0:job.checkpoint(tag+'_'+str(j),j)
            if (ROOT/'halt').exists():return
if __name__=='__main__':
    tag=sys.argv[1]
    run135(tag)
    flush()
    if tag=='15_95_29' and not (ROOT/'halt').exists():
        import trellis139
        p=Problem()
        trellis139.run(p,'margin_fit1','flex_margin')
        trellis139.run(p,'three_fit2','flex_three',{10:20,12:20,14:18})
        trellis139.run(p,'pair111_fit1','flex_pair',{12:20,14:16})
        del p
    release135(tag)




