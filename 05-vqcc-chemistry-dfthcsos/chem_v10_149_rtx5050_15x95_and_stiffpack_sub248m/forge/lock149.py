# SPDX-License-Identifier: Apache-2.0
from guard135 import start135,release135
from v9_lock import *
def run():
    start135()
    assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32
    p=Problem()
    best=min((ROOT/'runs/continuous').glob('15_95_29*.json'),key=lambda f: json.loads(f.read_text())['e_c_mHa'])
    with np.load(best.with_suffix('.npz')) as z:u,w=z['U'],z['W']
    ed=np.array(json.loads(Path('inputs/tree139.json').read_text())['edges'])
    job=Lock(p,ed,u,w,beta=1.e-6)
    tag='deep15'
    dest=Path('runs/deep15.npz')
    stages=390
    counts=np.rint(np.geomspace(15,job.nu,stages)).astype(int)
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    first=1
    if dest.exists():
        with np.load(dest) as z:
            assert np.array_equal(ed,z['edges'])
            job.x=job.join(gpu(z['theta']),gpu(z['w']))
            job.active=gpu(z['active'],t.bool)
            first=int(z['stage'])+1
    log('locked_input',first=first,source=str(best),**job.measure(),**stats())
    start=clock()
    for j in range(first,stages+1):
        target=int(counts[j-1])
        job.lock(target,j)
        job.solve((166 if target<job.nu*.12 else 148) if j<stages else 590)
        if j in (1,70,130,195,245,290,320,350,375,389):job.polish(4,72)
        assert int(job.active.sum())==job.nu-target
        if j%10==0 or j==1 or Path('halt').exists():
            job.checkpoint(tag,j)
            log('lock',tag=tag,j=j,locked=target,elapsed=clock()-start,**job.measure(),**stats())
            if Path('halt').exists():return
    assert not job.active.any()
    Path('runs/lock149.done').write_text('complete')
if __name__=='__main__':
    run()
    release135('lock149')

