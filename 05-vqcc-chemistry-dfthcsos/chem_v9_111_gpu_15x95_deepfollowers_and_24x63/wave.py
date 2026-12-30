# SPDX-License-Identifier: Apache-2.0
"""Staged, follower-first locking, or coupled reopening of a discrete table."""
from descent import *
from quartets import gpu_quads
from topology import load_wave,angles
def signed(q):return (q.astype(int)+64)%128-64
def wrap(th,e):
    y=th/STEP
    q,d,_=frame((np.rint(y).astype(int)%128).astype('u1'),e,0)
    return (signed(q)+d*(y-y.round()))*STEP
def angles_job(p,base,name,pre=0):
    q,e,w,o=read(base if base!='wave' else 'margin')
    if base=='wave':
        u,w,o=load_wave(15)
        assert np.allclose(np.linalg.norm(u,axis=-1),1)
        job=Lock(p,e,u,w,beta=1.35e-6)
        for j,k in enumerate(np.unique(np.rint(np.geomspace(15,15000,max(1,pre))).astype(int)) if pre else []):
            job.lock(int(k),j+1)
            job.solve(65)
            if j in (pre//3,2*pre//3,pre-1):job.polish(4,86)
            if j%15==0 or j+1==pre:
                job.checkpoint(name+'_pre',j)
                log('pre',name=name,j=j,k=int(k),**job.measure())
        th,w=job.state()
        active=cpu(job.active)
        th=wrap(th,e)
    else:
        th=signed(q[N:])*STEP
        active=np.ones_like(th,bool)
    return q,e,w,o,th,active
def price(p,e,th,w,one,o):
    n=len(th)
    B=ChartProxy(p,e,th,w)
    h=B.s
    q=(np.rint(th/STEP).clip(-32,31).astype(int)%128).astype('u1')
    g=2*h*(signed(q)-th/STEP)+B.grad/STEP
    H=p.chem.base-full(o.ravel()@B.y)
    V=co.decode(one,e);err,ev,U,v,idx=co.matched(H,V)
    g1,a=co.chart_gradient(one,e,2*v[:,None]*(V@err))
    h1=(a*v[:,None])**2
    return np.vstack([one,q]),np.vstack([2*g1/STEP,g]),np.maximum(np.vstack([2*h1,h]),1.e-24)
class ChartProxy:
    def __init__(self,p,e,th,w):
        grid=Grid(p,th/STEP,w,e)
        W,Y=grid.w,grid.Y
        self.y=cpu(Y.view(-1,D))
        gp=W@(Y.view(-1,D)@grid.E).view_as(Y)
        gu=2*((gp*p.s).index_select(-1,p.sym.flatten()).view(-1,N,N)@grid.u[:,:,None])
        self.grad=cpu(grid.chart.backward(gu.squeeze(-1),grid.aux))
        s=stiffness(gpu(th),W,e,grid.u,grid.aux[0])
        b=((W@(Y@Y.mT))*W).sum(-1).view(-1,1)*grid.aux[0].square()
        self.s=cpu(.125*s+.5*b)
def wave(p,name,spec,seed=711,base='wave',pre=0,stages=36,steps=48):
    layout0=layout(spec)
    log('begin111',name=name,seed=seed,layout=layout0,base=base,mode='wave',pre=pre,stages=stages,steps=steps)
    q,e,w,o,th,active=angles_job(p,base,name,pre)
    q,g,h=price(p,e,th,w,q[:N],o)
    old=e
    q,e,g,h=arrange(q,e,g,h,layout0,seed,7300,.095,.85)
    perm=np.array([np.flatnonzero((old==row).all(1))[0] for row in e])
    th,active=th[:,perm].copy(),active[:,perm].copy()
    a=cost(q,g,h,.018)*float(4e6*STEP**2);a[:N]*=.09
    parts=[Part(i,j,m,seed,a,True) for i,j,m in groups(layout0)]
    ix=match(parts,q,95,seed,6,2)
    if any(c.terminal for c in parts):ix=gpu_quads(parts,ix,95,7)
    order=cpu(ix);sub=order[N:]-N
    q=q[order];w=w.reshape(-1,29)[sub].reshape(15,95,29)
    th,active=th[sub].copy(),active[sub].copy()
    job=Lock(p,e,co.decode(q[N:],e),w,beta=1.25e-6)
    job.x=job.join(gpu(th),gpu(w))
    job.active=gpu(active,t.bool)
    rng=np.random.default_rng(seed)
    locked={};placed=[]
    del a
    for j,c in enumerate(reversed(parts)):
        th,w=job.state()
        current,g,h=price(p,e,th,w,q[:N],o)
        a=cost(current,g,h,.012)*float(4e6*STEP**2);a[:N]*=.1
        c.init(a);del a
        for _ in range(2):c.retag(rngs(len(q)),rng)
        q=current
        q[:,c.sl],val=c.trace(rngs(len(q)),32)
        th[:,c.sl]=signed(q[N:,c.sl])*STEP
        placed.append(c)
        locked.update({k:v for k,v in layout0.items() if c.sl.start<5*k<c.sl.stop})
        check(q,locked)
        job.x=job.join(gpu(th),gpu(w))
        job.active[:,c.sl]=False
        job.guide.zero_()
        job.solve(125)
        job.polish(6,76)
        job.solve(65)
        th,w=job.state()
        # Restore the angle chart. Locked rows are immutable, so the first
        # active leaders at an interval endpoint are re-evaluated in place.
        th=th.clip(-32*STEP,31*STEP)
        q[N:]=(np.rint(th/STEP).astype(int)%128).astype('u1')
        check(q,locked)
        grid=Grid(p,q[N:],w,e);grid.canonical=True
        grid.forbid[:,gpu(mask(locked),t.bool)]=True
        grid.refit(2,.24)
        for k in range(2):grid.sweep(k==1)
        alt=((cpu(grid.q).round().astype(int))%128).astype('u1')
        # Admit proposals on the rounded unlocked grid close to its optimum.
        shift=signed(alt)-signed(q[N:])
        live=cpu(job.active)
        th[live]+=STEP*shift[live]*.12
        q[N:]=alt
        ww=cpu(grid.w)
        H=p.chem.base-full(o.ravel()@cpu(grid.Y.view(-1,D)))
        q[:N],err=anneal(q[:N],e,H,mask(locked),seed+j,50)
        del grid
        check(q,locked)
        job.x=job.join(gpu(th),gpu(w))
        job.solve(80)
        job.checkpoint(name+'_part'+str(j),j)
        export(name+'_wave'+str(j),q,e,ww,o)
        log('stage',name=name,locked=locked,count=len(locked),one=err*1000,lm=job.lm,**job.measure(),**stats())
        if Path('halt').exists():return
    save('runs/'+name+'.json',dict(layout=layout0,seed=seed,omit=True,take=order.tolist(),parts=[dict(lo=[cpu(v).tolist() for v in c.lo],hi=[cpu(v).tolist() for v in c.hi],P=c.P.tolist()) for c in parts]))
    n=int(job.active.sum());basecount=job.nu-n
    for j,target in enumerate(np.unique(np.rint(np.geomspace(9,n,stages)).astype(int))):
        th,_=job.split(job.x)
        th.clamp_(-32*STEP,31*STEP)
        job.lock(basecount+int(target),j+1)
        job.solve(steps)
        if j in (stages//3,2*stages//3,stages-2):job.polish(4,80)
        if j%20==0:log('closing',name=name,j=j,**job.measure())
    job.solve(350)
    th,w=job.state()
    q[N:]=(np.rint(th/STEP).astype(int)%128).astype('u1')
    check(q,layout0)
    log('relocked',name=name,**job.measure())
    export(name+'_projection',q,e,w,o)
    del job
    q,w=gridpass(p,name,q,e,w,o,layout0,parts,True,2)
    export(name+'_grid',q,e,w,o)
    del parts
    flush()
    fix(p,name,'grid',name,5,3)
if __name__=='__main__':
    os.environ['COUPLED_GPU']='1'
    start()
    try:
        compiled();p=Problem()
        for arg in sys.argv[1:]:
            a=arg.split(',')
            wave(p,*a[:2],int(a[2]),a[3],*map(int,a[4:]))
            if Path('halt').exists():break
            flush()
    finally:finish()
