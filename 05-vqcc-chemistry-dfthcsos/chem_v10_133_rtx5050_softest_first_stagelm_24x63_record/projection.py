# SPDX-License-Identifier: Apache-2.0
"""Bank syndromes, conditional XOR prices, and full-domain terminal constraints."""
from trellis import *
import trellis as trls
def draw(seed,k):
    rng=np.random.default_rng(seed)
    while True:
        p=rng.integers(1,1<<k,size=(5,6),dtype=np.int32)
        if ranks.gf2((p.ravel()[:,None]>>np.arange(k))&1)==k:return p
def costs(job,x,e,w,o,j,pair):
    th,_=job.split(job.x)
    u,aux=job.chart.forward(th)
    h2=cpu(stiffness(th,gpu(w),e,u,aux[0]))*.25
    H=hamiltonian(job.p,cpu(u).reshape(*w.shape[:2],N),w,o)
    v=decode(x[:N],e)
    _,_,_,vals,_=co.matched(H,v)
    _,amp=co.chart_gradient(x[:N],e,np.zeros_like(v))
    h=np.vstack([.14*(amp*vals[:,None])**2,h2]).clip(min=1.e-23)
    s=slice(5*(j-1),5*(j+1))
    v=gpu(x[:,s],t.float32)
    d=((rngs(64)+32)%64-32).float()-v[:,:,None]
    c=gpu(h[:,s],t.float32)[:,:,None]*d.square()
    if pair:return lane(c)
    fixed=i32(words(x[:,cols(j-1)])&63)
    return c[:,5:].gather(2,(fixed[:,:,None]^rngs(64)).long()),fixed
def project(job,x,e,w,o,j,r,l,pair):
    compiled()
    guard(t)
    z,first=costs(job,x,e,w,o,j,pair)
    n,k=len(z),30-r
    trials=[]
    best=float('inf')
    # Exhaustive primary syndrome cost for each trial, then quartet
    # completion. Select basis on final feasible cost, not the lower bound.
    for a in range(3 if r==16 else 2):
        seed=130000+13*j+a
        P=draw(seed,k)
        lookup=i32(np.bitwise_xor.reduce((((np.arange(64)[:,None]>>np.arange(6))&1)[None,:,:]*P[:,None,:]),axis=2))
        tags=[];bound=0.
        block=512 if k==14 else 96
        for start in range(0,n,block):
            guard(t)
            v=solve(z[start:start+block],lookup,k)
            banks=len(v)//16
            b=v[:banks*16].view(banks,16,-1).sum(1)
            if len(v)%16:b=t.cat([b,v[banks*16:].sum(0,keepdim=True)])
            val,btag=b.min(1)
            bound+=float(val.sum())
            tags.append(btag.repeat_interleave(16)[:len(v)])
            del v,b
        tag=t.cat(tags)
        delta,price=terminal(z,tag,P,l,K=48)
        loss=float(price.double().sum())
        trials.append(dict(seed=seed,unconstrained_price=bound,constrained_price=loss))
        if loss<best:
            if pair:leader=first[rngs(n)[:,None],rngs(5),delta].long()
            else:leader=first.long()
            winner=cpu(t.cat([leader,leader^delta],1))
            best=loss
            basis_seed=seed
    s=slice(5*(j-1),5*(j+1))
    if not pair:assert np.array_equal(words(x[:,cols(j-1)])&63,winner[:,:5])
    x[:,s]=(winner+32)%64-32
    guard(t)
    log('projection',batch=j,rank=r,L=l,pair=pair,trials=trials,**stats())
    return dict(basis_seed=basis_seed,projections=trials)

