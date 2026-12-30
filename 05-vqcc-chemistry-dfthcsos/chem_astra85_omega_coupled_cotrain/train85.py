# SPDX-License-Identifier: Apache-2.0
"""Closed loop on the official integral contraction. Only score82 issues metrics.
The packed projector adjoint follows #82 structured82 and #78 physics.
"""
from run85 import *


def grad_theta(x, angles, w, o, alpha=.12):
    """Jacobian of ||Y^T Y-M||^2 + alpha ||one-body error||^2.
    angles in physical pi/64 bins. Gradients are for a fixed matching branch.
    """
    u=decode(angles,x.e);v=u[N:];r,b,c=w.shape
    y=tensor(v,w)
    h=x.base-unpack(o.ravel()@y)
    e,ev,U,vals,perm=matched(h,u[:N])
    adj=np.empty_like(ev);adj[perm]=proj(u[:N])@pack(e)
    gy=pack(e-(U*adj)@U.T)
    z=(w@o[:,:,None]).reshape(-1)
    tmp=(y@y.T)@y-y@x.M
    grad=(4*(w@tmp.reshape(r,c,-1))).reshape(-1,len(I))
    grad+=2*alpha*z[:,None]*gy
    gu=np.empty_like(u);gu[:N]=4*alpha*vals[:,None]*(u[:N]@e)
    for i in range(0,len(v),96):
        sl=slice(i,i+96)
        gu[N:][sl]=2*(unpack(grad[sl])@v[sl,:,None])[:,:,0]
    del tmp,grad
    a=np.zeros_like(u);a[:,0]=1.
    amp=np.empty_like(angles,dtype=float);g=np.empty_like(amp)
    co=np.cos(step*angles);si=np.sin(step*angles)
    for k,(i,j) in enumerate(x.e):
        amp[:,k]=a[:,i];a[:,j]=si[:,k]*amp[:,k];a[:,i]*=co[:,k]
    for k in range(74,-1,-1):
        i,j=x.e[k]
        g[:,k]=step*amp[:,k]*(co[:,k]*gu[:,j]-si[:,k]*gu[:,i])
        gu[:,i]=co[:,k]*gu[:,i]+si[:,k]*gu[:,j]
    return g


def relax(x,q,w,o,H,n,L,P,steps=4,seed=85):
    head=5*(14-n)
    initial=bank.signed(q[:,head:]).astype(float)
    shape=(A,n+1,5)
    parity=om.parity_loss_l12 if L==12 else om.parity_loss_l6
    # The smooth signed bits have zero derivative at every integer bin.
    # A small deterministic dither leaves that stationary set.
    gen=np.random.default_rng(seed)
    t=(initial+gen.uniform(-.12,.12,initial.shape)).clip(-32,31)
    hh=H[:,head:].copy();hh[:N]*=.12
    log=[]
    phys=q.astype(float)
    for k in range(steps):
        mu=.0002*4**k
        phys[:,head:]=q[:,head:].astype(float)+(t-initial)
        g=grad_theta(x,phys,w,o)[:,head:]
        p,gp=parity(t.reshape(shape),P,return_grad=True,rank_weight=.35)
        gp=gp.reshape(t.shape)
        # Diagonal GN scaling with a parity trust term and signed box.
        dt=(-(g+mu*gp)/(2.8*hh+mu*2.e-5+1e-13)).clip(-.48,.48)
        t=(t+dt).clip(-32,31)
        log.append(dict(mu=mu,soft=p,chem_grad_norm=np.linalg.norm(g),xor_grad_norm=np.linalg.norm(gp),
                        step_rms=np.sqrt(np.mean(dt**2))))
    last=parity(t.reshape(shape),P,rank_weight=.35)
    return t.reshape(shape),log,last


def cycle(x,q,w,o,H,n,m,L,trials=6,steps=4,seed=85,rankseed=82,grid=False,learn=False):
    """Reprice full product codes and choose a global P after relaxation."""
    shape=(A,n+1,5);head=5*(14-n)
    src=q[:,head:].reshape(shape);h=H[:,head:].reshape(shape)
    P=bank.output_basis(m,rankseed)
    t=time.time()
    if steps:
        target,log,last=relax(x,q,w,o,H,n,L,P,steps,seed)
    else:
        target,log,last=bank.signed(src).astype(float),[],None
    print('relax',m,L,time.time()-t,log,last,flush=True)
    opt=None;costs={}
    for s in ([rankseed,85,87] if learn and m<30 else [rankseed]):
        b=bank.output_basis(m,s)
        if grid and L==6 and m==30:
            r=om.grid_recover(src,h,target,passes=3)
        else:
            r=om.project_chain(src,h,b,L,trials=trials,seed=seed,target=target)
        costs[s]=r['loss']
        if opt is None or r['loss']<opt['loss']:
            opt=r;P=b;chosen=s
    # Conditional word-level moves in either neighboring delta are permitted.
    q=q.copy()
    q[:,head:]=opt['words'].reshape(A,-1)
    cost=h*(bank.signed(opt['words'])-bank.signed(src))**2
    meta=dict(m=m,L=L,n=n,c=w.shape[2],seed=seed,rankseed=chosen,trials=trials,soft_trace=log,soft_after=last,
              P_search=costs,H_after=cost.sum(),H_two=cost[N:].sum(),H_one=cost[:N].sum(),
              time_project=time.time()-t,peak_projection=rss(),grid=grid)
    print('cycle',m,L,meta['H_after'],meta['H_two'],costs,flush=True)
    return q,w,o,meta


def conditional(x,q,w,o,n,L,P,alpha=.065,trials=3):
    """Re-open all deltas under the tangent of current physical residuals."""
    head=5*(14-n);shape=(A,n+1,5)
    u=decode(q,x.e);h=x.base-unpack(o.ravel()@tensor(u[N:],w))
    vals=matched(h,u[:N])[3]
    H=bank.curvature(q,x.e,w,vals)
    z=(w@o[:,:,None]).reshape(-1)
    H[N:]+=alpha*2*step**2*(z[:,None]**2)*((u[N:]**2)@support(x.e).T)
    H[:N]*=alpha
    g=grad_theta(x,q.astype(float),w,o,alpha)
    cur=q[:,head:].reshape(shape);hh=H[:,head:].reshape(shape)
    # Damping bounds simultaneous moves, including nearly dead branches.
    target=(bank.signed(cur)-(g[:,head:].reshape(shape)/(2.9*hh+1.e-19)).clip(-3,3)).clip(-32,31)
    r=om.project_chain(cur,hh,P,L,trials=trials,initial=cur,target=target)
    new=r['words']
    out=q.copy();out[:,head:]=new.reshape(A,-1)
    d0=cur[:,1:]^cur[:,:-1];d1=new[:,1:]^new[:,:-1]
    changes=(d0!=d1).sum((0,2))
    w,o=gap_retract(x,tensor(decode(out[N:],x.e),w),w,o)
    verify(x,out,P,L,n)
    return out,w,o,dict(edits=int((cur!=new).sum()),delta_edits=changes.tolist())


def run(spec):
    mode,c,n,m,L,trials,rounds=spec.split(',')
    c,n,m,L,trials,rounds=map(int,(c,n,m,L,trials,rounds))
    name=f'{mode}_{c}_{n}_{m}_{L}';path='tables/'+name+'.npz'
    if Path(path).exists():return path
    x=load(c)
    q,w,H,info=order(x,c,n,L)
    grid=mode in ('G','CG','CP')
    steps=4 if mode.startswith('C') else 0
    q,w,o,meta=cycle(x,q,w,x.o,H,n,m,L,trials,steps,grid=grid,learn=mode=='CP')
    meta.update(order=info['key'],mode=mode)
    if mode=='CP':
        q,w,o,meta['refresh']=conditional(x,q,w,o,n,L,bank.output_basis(m,meta['rankseed']))
    finish(x,q,w,o,meta,name,rounds)
    return path

if __name__=='__main__':
    for s in sys.argv[1:]:
        file=run(s)
        gc.collect()
        if not Path('receipts/'+Path(file).stem+'.json').exists():readback([file])
    check()
