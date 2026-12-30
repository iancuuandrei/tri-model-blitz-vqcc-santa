# SPDX-License-Identifier: Apache-2.0
"""Macro-stage locking with one to six finer round/relax steps per stage."""
from relock import *
from discrete import Grid,load
from treesearch import search
def fine(p,r,name,tree,beta=1.25e-6,stages=240,effort=4,steps=80,conf=.68,rate=1.,resume=''):
    tic=clock()
    u,w,o=load_wave(r)
    if tree=='archived':e=np.load(A/'runs/T167_archived/edges.npy')
    else:e=np.array(json.loads(Path('runs/'+tree+'.tree.json').read_text())['edges'])
    save('runs/'+name+'.tree.json',dict(edges=e.tolist(),source=tree))
    job=Relock(p,e,u,w,beta)
    job.frac=0.
    job.global_pre=0
    job.eps=7.e-5
    job.conf,job.rate=conf,rate
    prev=0
    if resume:
        with np.load(f'runs/{resume}.npz') as z:
            assert np.array_equal(e,z['edges'])
            job.x=job.join(gpu(z['theta']),gpu(z['w']))
            job.active=gpu(z['active'],t.bool)
            prev=int((~job.active).sum())
    log('micro_setup',tag=name,tree=tree,stages=stages,effort=effort,beta=beta,steps=steps,conf=conf,rate=rate,resume=resume)
    # Concentrate substeps near 300..12000 where most of the squared
    # error is accumulated. Use the actual size of each shape.
    counts=np.rint(np.geomspace(11,job.nu,stages)).astype(int)
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    for j in range(1,stages+1):
        target=int(counts[j-1])
        if target<=prev:continue
        n=effort if target<.12*job.nu else max(1,effort//2)
        n=min(n,target-prev)
        for k,size in enumerate(np.linspace(prev,target,n+1)[1:].round().astype(int)):
            if rate==0:Lock.lock(job,int(size),j if k==0 else -1)
            else:job.lock(int(size),j if k==0 else -1)
            budget=steps if target>=155 else int(1.35*steps)
            if target>job.nu*.12:budget=int(.85*steps)
            job.solve(budget if size<job.nu else 560)
        prev=target
        if j in (3,55,91,120,143,166,185,203,225,stages-1):
            job.polish(4,86)
        if j%10==0 or j==stages:
            job.checkpoint(name,j)
            rec=job.measure()
            log('lock',tag=name,j=j,locked=target,elapsed=clock()-tic,it=job.it,lm=job.lm,evals=job.evals,**rec,**stats())
            assert peak()<850000000
            if j%40==0 and j<stages:job.checkpoint(name+str(j),j)
            if Path('halt').exists():return False
    return True
def main():
    p=Problem()
    for arg in sys.argv[1:]:
        if arg.startswith('search'):
            r=int(arg[6:])
            search(p,r,f'tree{r}_')
        elif arg.startswith('residue:'):
            from residue import shared
            os.environ['COUPLED_GPU']='1'
            tag,name,count=arg.split(':')[1:]
            shared(p,tag,name,int(count))
        elif arg.startswith('finish:'):
            import recover
            os.environ['COUPLED_GPU']='1'
            tag,name,kappa=arg.split(':')[1:]
            log('finish',name=name,**recover.run(tag,name,float(kappa)))
        elif arg.startswith('grid:'):
            _,tag,out,n=arg.split(':')
            grid=Grid(p,*load(tag))
            grid.descent(out,int(n))
            del grid
        else:
            types=(int,str,str,float,int,int,int,float,float,str)
            args=[f(v) for f,v in zip(types,arg.split(','))]
            if not fine(p,*args):return
        flush()
        if Path('halt').exists():return
if __name__=='__main__':
    start()
    try:main()
    finally:finish()


