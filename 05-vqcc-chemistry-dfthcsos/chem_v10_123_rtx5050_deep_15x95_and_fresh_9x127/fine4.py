# Modified by #113. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Staged, resumable physical-word locking. Runs with the same algebra on CPU and CUDA."""
from pathlib import Path
import math
import numpy as np
import torch as t
from shared_residue import chart,check,fit,depths,validate
from schur_fast import derivatives,schur_torch
from stage_lm import StageLM

def stiffness(model):
    """B-by-B weight-eliminated Schur at current directions, all groups batched."""
    u=model.u.detach().cpu().double().numpy()
    v,du=derivatives(u,np.asarray(model.edges))
    cast=lambda x:t.as_tensor(x,device=model.M.device,dtype=model.M.dtype)
    try:
        s=schur_torch(cast(v),model.w,cast(du),block=32)
    except t.linalg.LinAlgError:
        s=schur_torch(cast(v),model.w,cast(du),eps=1.e-12,block=32)
    return s.clamp_min(0).cpu().numpy().reshape(-1,len(model.edges))

def lock_batch(theta,frozen,mid,s,levels,bits,remaining,rng):
    """All active suffix entries of one row/lane form one indivisible packet.
    Free-prefix words are singletons. Pricing is per newly frozen coordinate."""
    half=1<<(bits-1)
    x=(theta/(np.pi/half)-mid+half)%(2*half)-half
    q=fit(x,s,mid,levels,bits)[0]
    k=x.shape[1]
    d=depths(levels,k)
    addr=np.arange(x.size).reshape(x.shape)
    for lane in range(5):
        ix=np.flatnonzero((d>0)&(np.arange(k)%5==lane))
        if len(ix):addr[:,ix]=addr[:,ix[0],None]
    free=~frozen
    active,inv,count=np.unique(addr[free],return_inverse=True,return_counts=True)
    if not len(active):return frozen.copy(),q
    delta=(q-mid+half)%(2*half)-half-x
    damage=np.bincount(inv,weights=(s*delta**2)[free])/count
    order=np.argsort(damage*rng.uniform(.94,1.06,len(active)))
    goal=math.ceil(free.sum()/remaining)
    n=1+int(np.searchsorted(np.cumsum(count[order]),goal))
    if remaining==1:n=len(active)
    add=np.isin(addr,active[order[:n]])
    return frozen|add,q

def lbfgs(model,iters,graphs=False):
    """FP64 Armijo/Wolfe trials with analytical stage adjoint. Reject any regression."""
    if iters<=0:return 0
    before=float(model.E.square().sum())
    theta=model.theta.clone()
    w=model.w.clone()
    # Scale the variables by the inverse square root of the local diagonal.
    X=model.X.view(model.w.size(0),model.w.size(2),-1)
    G=X@X.mT
    dt=4*((model.w@G)*model.w).sum(-1,True)*model.a.square()
    dw=2*G.diagonal(dim1=-1,dim2=-2)[:,None,:]
    scale=lambda a:(a+.002*a.mean().clamp_min(1e-12)).rsqrt()
    st=scale(dt).masked_fill(model.frozen,0)
    sw=scale(dw)
    a=t.zeros_like(theta,requires_grad=True)
    b=t.zeros_like(w,requires_grad=True)
    opt=t.optim.LBFGS([a,b],lr=1.,max_iter=iters,history_size=20,tolerance_grad=1.e-12,
                      tolerance_change=1.e-16,line_search_fn='strong_wolfe')
    @t.no_grad()
    def fg():
        model.theta=theta+st*a
        model.w=w+sw*b
        model.refresh()
        g,h=model.vjp(model.E)
        return .5*model.E.square().sum(),g*st,h*sw
    graph=None
    if graphs and model.M.is_cuda:
        side=t.cuda.Stream()
        side.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(side):
            for _ in range(3):fg()
        t.cuda.current_stream().wait_stream(side)
        graph=t.cuda.CUDAGraph()
        with t.cuda.graph(graph,stream=side):buffers=fg()
    calls=0
    @t.no_grad()
    def closure():
        nonlocal calls
        calls+=1
        if graph is None:loss,a.grad,b.grad=fg()
        else:
            graph.replay()
            loss,g,h=buffers
            a.grad=g.clone();b.grad=h.clone()
            loss=loss.clone()
        return loss
    opt.step(closure)
    with t.no_grad():
        model.theta=theta+st*a
        model.w=w+sw*b
        model.refresh()
        if not float(model.E.square().sum())<=before:
            model.theta=theta;model.w=w
            model.refresh()
    return calls

def write_state(path,**values):
    path=Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.partial.npz')
    np.savez(tmp,**values)
    tmp.replace(path)

def lock(M,u,w,edges,carrier,levels,bits=7,seed=110,stages=240,iters=4000,cg=16,
         lm_steps=1,graphs=False,state=None,tag='',log=None,whiten_every=10):
    if stages<1 or bits not in (6,7,8):raise ValueError('invalid lock settings')
    e=validate(edges)
    r,b,c=w.shape
    k=len(e)
    x,_,mid=chart(u.reshape(-1,k+1),e,carrier,bits)
    unit=np.pi/(1<<(bits-1))
    theta=(x+mid)*unit
    frozen=np.zeros_like(theta,dtype=bool)
    start=0
    damping=1e-4
    if state is not None and Path(state).is_file():
        with np.load(state,allow_pickle=False) as z:
            for key,expected in dict(tag=tag,stages=stages,bits=bits,seed=seed,edges=e,carrier=carrier,levels=levels).items():
                if not np.array_equal(z[key],expected):raise ValueError('resume mismatch '+key)
            theta,frozen,w=z['theta'],z['frozen'],z['w']
            start=int(z['done']);damping=float(z['damping'])
    cast=lambda x:t.as_tensor(x,device=M.device,dtype=M.dtype)
    model=StageLM(M,e,cast(theta).reshape(r,b,k),cast(w),frozen.reshape(r,b,k),damping)
    history=[]
    for j in range(start,stages):
        s=stiffness(model)
        new,q=lock_batch(theta,frozen,mid,s,levels,bits,stages-j,np.random.default_rng([seed,j]))
        theta=np.where(new&~frozen,q*unit,theta)
        frozen=new
        model.theta=cast(theta).reshape(r,b,k)
        model.set_mask(frozen.reshape(r,b,k))
        model.refresh()
        if j==stages-1 or (whiten_every>0 and (j+1)%whiten_every==0):
            model.whiten()
        calls=lbfgs(model,iters,graphs)
        accepts=sum(model.step(cg)['accepted'] for _ in range(lm_steps))
        theta=model.theta.detach().cpu().numpy().reshape(-1,k)
        weights=model.w.detach().cpu().numpy()
        rec=dict(stage=j+1,locked=int(frozen.sum()),total=int(frozen.size),calls=calls,
                 accepted=accepts,objective_norm=float(model.E.norm()))
        history.append(rec)
        if log:log(**rec)
        if state is not None:
            write_state(state,theta=theta,w=weights,edges=e,carrier=carrier,levels=levels,
                        seed=seed,stages=stages,bits=bits,frozen=frozen,done=j+1,damping=model.damping,tag=tag)
    assert frozen.all() and np.max(abs(theta/unit-np.rint(theta/unit)))<1e-7
    words=np.rint(theta/unit).astype(int)%(1<<bits)
    check(words,levels,carrier,bits)
    return words,model.u.detach().cpu().numpy(),model.w.detach().cpu().numpy(),history
