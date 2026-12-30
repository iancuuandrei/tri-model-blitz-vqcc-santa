# SPDX-License-Identifier: Apache-2.0
"""Retag high banks against the current residual and reopen the free angular prefix.
Acceptance always recomputes the full aggregate before committing any change."""
from campaign111 import *
def retag(p,q,e,w,o,c,rate,seed):
    grid=Grid(p,q[N:],w,e)
    g,h=costs(grid,q[:N],o)
    C=cost(q,np.clip(g,-16*h,16*h),h*rate,-1)
    c.init(C)
    old=[v.clone() for v in c.hi]
    c.retag(rngs(len(q)),np.random.default_rng(seed),True)
    # First 5 high entries are held through this proposal only. They were
    # jointly optimized during initial assignment, including the boundary bank.
    for a,b in zip(c.hi,old):a[:5]=b[:5]
    c.update()
    words,_=c.trace(rngs(len(q)),32)
    trial=q.copy()
    trial[80:,c.sl]=words[80:]
    uu=grid.chart.forward(gpu(trial[N:])*STEP)[0];pp=p.project(uu)
    z=exact_score(grid.E,grid.P,grid.w,grid.Y,pp.view(*w.shape[:2],1,D),None,None,False)
    block=np.arange(N,len(q))//16
    f=np.bincount(block,weights=cpu(z.flatten()))
    seq=np.argsort(f)
    count=int((f<-1.e-16).sum())
    base=grid.cost
    chosen=np.zeros(len(f),bool);gain=0
    while count:
        pick=np.zeros(len(f),bool)
        pick[seq[:count]]=True
        t0=pick[np.arange(len(q))//16]
        result=q.copy();result[t0]=trial[t0]
        grid.q=gpu(result[N:]);grid.refresh()
        if grid.cost<base:
            gain=base-grid.cost;chosen=pick;q=result;break
        count//=2
    for j in range(len(old)):
        c.hi[j]=t.where(gpu(chosen,t.bool),c.hi[j],old[j])
    c.update()
    return q,gain*1.e6
def proximal(p,q,e,w,layout,rad=.7):
    # A bounded update in the continuous angular chart. Remain in the
    # original rounding basin for any large excursion of an inactive ray.
    job=Lock(p,e,co.decode(q[N:],e),w,beta=1.2e-6)
    job.active[:,gpu(mask(layout),t.bool)]=False
    orig=gpu(((q[N:].astype(int)+64)%128-64)*STEP)
    job.x=job.join(orig,gpu(w))
    # Short LM pulse and a bounded interpolation. The new proposal is
    # passed through exact joint descent before the integer grid is replaced.
    job.polish(3,70)
    th,wc=job.split(job.x)
    d=th-orig
    th=orig+d.clamp(-rad*STEP,rad*STEP)
    job.x=job.join(th,gpu(w)+.18*(wc-gpu(w)))
    u,aux=job.chart.forward(th)
    h=stiffness(th,gpu(w),e,u,aux[0])*.25
    job.guide=.22*h*job.active
    job.solve(150)
    th,wc=job.split(job.x)
    cand=q.copy()
    cand[N:]=(cpu(((th/STEP).round().clamp(-32,31)))%128).astype('u1')
    start=Grid(p,q[N:],w,e)
    grid=Grid(p,cand[N:],cpu(wc),e)
    grid.forbid[:,gpu(mask(layout),t.bool)]=True
    grid.canonical=True
    for m in (False,True,False):grid.sweep(m)
    grid.refit(4,.25)
    log('prox',old=math.sqrt(start.cost)*1000,proposed=math.sqrt(grid.cost)*1000,n=int((cand!=q).sum()))
    if grid.cost<start.cost:
        q[N:]=(cpu(grid.q).round().astype(int)%128).astype('u1')
        w=cpu(grid.w)
    return q,w
def refine(p,source,name,extra=6,suffix='projection'):
    q,e,w,o,layout,omit,parts=opened(p,source,suffix)
    x=re.rawmodel(e)
    q,w=proximal(p,q,e,w,layout)
    check(q,layout,omit)
    for it in range(extra):
        H,err=coerror(p,q,w,o,e)
        if it%2==0:
            b,a=improve1(q,e,H,parts,layout,71+it,5)
        else:a=err
        alpha=.017 if a>.023 else .004 if a>.020 else .0007
        q,num,gain=block(p,q,e,w,o,layout,parts,alpha,it)
        check(q,layout,omit)
        high=0
        if it%2==1:
            for c in parts:
                q,z=retag(p,q,e,w,o,c,1.04 if it<4 else .9,111+it)
                high+=z
                check(q,layout,omit)
        if it%3==2:
            y=co.tensor(co.decode(q[N:],e),w)
            o=co.absorb_one(x,y,w,o,co.decode(q[:N],e),cut=.0196)
            w,o=co.gap_retract(x,y,w,o)
            log('high111',name=name,i=it,gain=gain,high=high,**re.screen(x,q,e,w,o))
        if Path('halt').exists():return
    save('runs/'+name+'.json',dict(layout=layout,seed=0,omit=omit,parts=[dict(lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi],P=c.P.tolist()) for c in parts]))
    audit_trial(name,x,q,w,o,layout,omit,'projection')
    del parts
    flush()
    qualify(p,name,'target_'+name,4,eta=2.2e-6,st=3)
def main(p,args):
    for arg in args:
        items=arg.split(',')
        refine(p,items[0],items[1],int(items[2]),*items[3:])
        flush()
        if Path('halt').exists():break
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    os.environ['BRANCH111']='1'
    start()
    try:compiled();main(Problem(),sys.argv[1:])
    finally:finish()
