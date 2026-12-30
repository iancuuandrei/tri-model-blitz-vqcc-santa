# SPDX-License-Identifier: Apache-2.0
"""Fit exactly separable transition syndromes on legal addresses, B5...B14.

For a=h*16+l the syndrome of the absolute five words in batch j is
seed[a] XOR high[j,h] XOR low[j,l]. The unconstrained seed cancels
from consecutive transitions. Each syndrome fixes five low bits and one
or two independent parities of bit 1. The zero carrier leaves 30 bits.
"""
import numpy as np
from table import audit
def groups(m):
    if m==24:return ((0,1,2,3,4),)
    if m==23:return ((0,1),(2,3,4))
    raise ValueError(m)

def syndrome(q,m):
    x=q[:,20:].reshape(-1,11,5)
    y=(x&1)@(1<<np.arange(5))
    for j,g in enumerate(groups(m)):
        y|=np.bitwise_xor.reduce((x[:,:,g]>>1)&1,axis=2).astype(int)<<(5+j)
    return y

def validate(q,m):
    assert q.dtype==np.uint8 and np.all(q<128) and np.all((q>>6)==((q>>5)&1))
    s=syndrome(q,m)
    d=s[:,:-1]^s[:,1:]
    i=np.arange(len(q))
    assert not np.any(d^d[i%16]^d[i//16*16]^d[0])
    ranks=audit(q)['M16'][5:]
    assert max(ranks)<=m
    return ranks

def _cost(x,g,h,m,goal=None):
    """Minimum separable quadratic over each coset, canonical [-32,31].
    For each parity group the cheapest opposite parity changes one lane.
    """
    S=1<<(30-m)
    n=len(x)
    ids=np.arange(n)
    if goal is None:
        cost=np.zeros((n,S),np.float64)
        states=np.arange(S)[None,:]
    else:
        states=goal[:,None]
        out=np.empty_like(x,dtype=int)
    lookup=[]
    for i in range(5):
        d=np.arange(4)[None,:]
        opt=x[:,i]-g[:,i]/np.maximum(1e-30,h[:,i])
        z=4*np.rint((opt[:,None]-d)/4).clip(-8,7).astype(int)+d
        u=z-x[:,i,None]
        c=g[:,i,None]*u+.5*h[:,i,None]*u**2
        lookup.append((z,c))
    for j,part in enumerate(groups(m)):
        par=np.zeros((n,S if goal is None else 1),np.int16)
        margin=np.full_like(par,np.inf,dtype=float)
        change=np.zeros_like(par)
        for i in part:
            z,c=lookup[i]
            low=(states>>i)&1
            v0=c[ids[:,None],low]
            v1=c[ids[:,None],low+2]
            bit=v1<v0
            par^=bit
            diff=np.abs(v1-v0)
            change=np.where(diff<margin,i,change)
            margin=np.minimum(margin,diff)
            if goal is None:cost+=np.minimum(v0,v1)
            else:out[:,i]=low[:,0]+2*bit[:,0]
        bad=par^((states>>(5+j))&1)
        if goal is None:cost+=margin*bad
        else:out[ids,change[:,0]]^=2*bad[:,0]
    if goal is None:return cost
    return np.stack([z[ids,out[:,i]] for i,(z,_) in enumerate(lookup)],axis=1)

def project(q,g,h,m,iterations=6):
    """Alternate exact minimization over address seeds, banks and lanes."""
    x=(q.astype(int)+64)%128-64
    a=len(x)
    s=syndrome(q,m)
    H=np.arange(a)//16
    L=np.arange(a)%16
    k=1<<(30-m)
    col=np.arange(k)
    hi=np.zeros((H[-1]+1,11),int)
    lo=np.zeros((16,11),int)
    # Start with the actual B4 syndrome. All other absolute codes are fitted.
    seed=s[:,0].copy()
    cost=np.empty((11,a,k))
    def batch(j):
        sl=slice(20+5*j,25+5*j)
        return x[:,sl],g[:,sl],h[:,sl]
    for j in range(11):cost[j]=_cost(*batch(j),m)
    row=np.arange(a)
    for it in range(iterations):
        total=np.zeros((a,k))
        for j in range(11):
            high=cost[j,row[:,None],(seed^lo[L,j])[:,None]^col]
            hi[:,j]=np.add.reduceat(high,np.arange(0,a,16),axis=0).argmin(1)
            low=cost[j,row[:,None],(seed^hi[H,j])[:,None]^col]
            lo[:,j]=np.array([low[l::16].sum(0).argmin() for l in range(16)])
            total+=cost[j,row[:,None],(hi[H,j]^lo[L,j])[:,None]^col]
        new=total.argmin(1)
        if it and np.array_equal(new,seed):break
        seed=new
    y=x.copy()
    for j in range(11):
        y[:,20+5*j:25+5*j]=_cost(*batch(j),m,seed^hi[H,j]^lo[L,j])
    out=(y%128).astype('u1')
    validate(out,m)
    return out

def smoke():
    rng=np.random.default_rng(164)
    q=(rng.integers(-32,32,(99,75))%128).astype('u1')
    g=rng.normal(size=q.shape)*.1
    h=rng.uniform(.1,2,q.shape)
    x=(q.astype(int)+64)%128-64
    reports={}
    for m in (23,24):
        y=project(q,g,h,m,3)
        sl=slice(20,25)
        c=_cost(x[:,sl],g[:,sl],h[:,sl],m)
        codes=syndrome(y,m)[:,0]
        d=((y[:,sl].astype(int)+64)%128-64)-x[:,sl]
        assert np.allclose((g[:,sl]*d+.5*h[:,sl]*d*d).sum(1),c[np.arange(len(y)),codes])
        reports[m]=validate(y,m)
    return reports
if __name__=='__main__':print(smoke())
