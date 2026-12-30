# SPDX-License-Identifier: Apache-2.0
"""Exact conditional minimization on chains of XOR constraints, 4 low address bits."""
import numpy as np
from angles import edges,from_words
from rank import deltas,ranks,reduce_basis,cols

def signed(u,b=7):
    # The sign of each subtree is passed to the parent. Top sign is a free
    # projector gauge. Clipping is avoided at the negative quarter turn.
    x=np.array(u,float,copy=True).reshape(-1,76)
    s=np.pi/(1<<(b-1))
    out=np.empty((len(x),75))
    m=1<<(b-2)
    for k,(p,q) in reversed(list(enumerate(edges))):
        a=np.arctan2(x[:,q],x[:,p])/s
        flip=np.floor((np.rint(a)+m)/(2*m)).astype(int)
        out[:,k]=a-2*m*flip
        x[:,p]=np.hypot(x[:,p],x[:,q])*(1-2*(flip&1))
    return out

def mixed_rank(z,b=7):
    r=[]
    for d in deltas(z):
        addr=np.arange(len(d))
        mix=d^d[addr%16]^d[addr//16*16]^d[0]
        r.append(len(reduce_basis(cols(mix,b))[0]))
    return r

def stiffness(w,o,u,one_vals,anchor_weight=.001):
    from dual import makeY
    x=makeY(u,w)
    r,b,c=w.shape
    y=w@x.reshape(r,c,-1)
    importance=2*np.sum(y*y,axis=-1)+anchor_weight*(w@o[...,None])[...,0]**2
    importance=np.r_[one_vals**2,importance.ravel()]
    # Each Jacobian angle column has norm equal to its subtree mass.
    return importance

def node_cost(th,importance):
    v=np.zeros((len(th),76))
    v[:,0]=1
    mass=np.zeros_like(th)
    for k,(p,q) in enumerate(edges):
        mass[:,k]=v[:,p]**2
        v[:,q]=v[:,p]*np.sin(th[:,k]*np.pi/64)
        v[:,p]*=np.cos(th[:,k]*np.pi/64)
    return (mass+1.e-14)*(importance[:,None]+1.e-18)

def schedule(weight,counts):
    # Allocate each bit to the least expensive free lane, lower bits first.
    level=np.zeros((15,5),int)
    for k,num in enumerate(counts):
        cost=weight[:,5*k:5*k+5].sum(0)
        for _ in range(num):
            s=int(np.argmin(np.where(level[k]<3,cost*4.**level[k],np.inf)))
            level[k,s]+=1
    assert (level<=3).all()
    return level

def best_lh(cost,iterations=5):
    """Fit min cost of a pure high XOR pure low function over any partial last bank."""
    n,m=cost.shape
    banks=(n+15)//16
    value=np.pad(cost,((0,banks*16-n),(0,0))).reshape(banks,16,m)
    l=np.zeros(16,int)
    options=np.arange(m)
    for _ in range(iterations):
        h=value[:,np.arange(16)[:,None],l[:,None]^options].sum(1).argmin(1)
        l=value[np.arange(banks)[:,None],:,h[:,None]^options].sum(0).argmin(0)
    return (h[:,None]^l).reshape(-1)[:n]

def lane(th,wt,level):
    # Given the syndrome s on an edge, predecessors have low t bits y xor s.
    # DP selects all 15 values jointly. A free edge splits the chain.
    n=len(th)
    bits=int(level.max())
    m=1<<bits
    states=np.arange(m)
    idx=np.arange(n)
    low=(-32+states)
    high=(31-(31-states)%m)
    values=np.clip(np.rint((th[:,:,None]-states)/m)*m+states,low,high).astype(int)
    C=(th[:,:,None]-values)**2*wt[:,:,None]
    labels=[]
    for k,t in enumerate(level):
        prev=C[:,k-1] if k else np.zeros((n,m))
        mask=(1<<t)-1
        costs=np.empty((n,1<<t))
        for s in range(1<<t):
            if k:
                prev_min=prev.reshape(n,-1,1<<t).min(1)
                costs[:,s]=(C[:,k]+prev_min[:,(states^s)&mask]).min(1)
            else:costs[:,s]=C[:,0,s::(1<<t)].min(1)
        labels.append(best_lh(costs) if t else np.zeros(n,int))
    def solve():
        back=[]
        dp=np.zeros((n,m))
        dp[:,1:]=np.inf
        for k,t in enumerate(level):
            size=1<<t
            blocks=dp.reshape(n,-1,size)
            prev=blocks.argmin(axis=1)*size+np.arange(size)
            ptr=prev[idx[:,None],(states&(size-1))^labels[k][:,None]]
            dp=dp[idx[:,None],ptr]+C[:,k]
            back.append(ptr)
        y=dp.argmin(axis=1)
        sol=np.empty((n,15),int)
        for k in range(14,-1,-1):
            sol[:,k]=values[idx,k,y]
            y=back[k][idx,y]
        return sol,float(dp.min(1).sum())
    sol,cost=solve()
    # Coordinate descent on the saved pure functions. For every proposed
    # syndrome at k, minimize the entire suffix and prefix exactly.
    for sweep in range(2):
        backward=[None]*15
        future=np.zeros((n,m))
        for k in range(14,-1,-1):
            backward[k]=future+C[:,k]
            t=level[k]
            f=backward[k].reshape(n,-1,1<<t).min(1)
            future=f[idx[:,None],(states&((1<<t)-1))^labels[k][:,None]]
        dp=np.zeros((n,m))
        dp[:,1:]=np.inf
        for k,t in enumerate(level):
            size=1<<t
            prev=dp.reshape(n,-1,size).min(1)
            if t:
                nxt=backward[k].reshape(n,-1,size).min(1)
                feasible=np.empty((n,size))
                for s in range(size):
                    feasible[:,s]=(prev[:,np.arange(size)^s]+nxt).min(1)
                new=best_lh(feasible)
                if feasible[idx,new].sum()<feasible[idx,labels[k]].sum():
                    labels[k]=new
            dp=prev[idx[:,None],(states&(size-1))^labels[k][:,None]]+C[:,k]
        alt,loss=solve()
        assert loss<=cost*(1+1.e-10)+1.e-12
        sol,cost=alt,loss
    return sol

COUNTS=[[0,0,2,2,2,2,3,3,3,3,4,4,4,4,4],
        [0,0,4,4,4,4,5,5,5,5,5,6,6,6,6],
        [0,2,6,6,7,7,8,9,9,10,10,11,11,12,12]]

def plant(th,wt,counts):
    level=schedule(wt,counts)
    z=np.empty(th.shape,int)
    for j in range(5):z[:,j::5]=lane(th[:,j::5],wt[:,j::5],level[:,j])
    assert z.min()>=-32 and z.max()<=31
    rank=mixed_rank(z%128)
    assert np.all(np.asarray(rank)<=30-np.asarray(counts)),(rank,counts)
    return z%128,level

if __name__=='__main__':
    rng=np.random.default_rng(42)
    for A in [1075,1219]:
        u=rng.normal(size=(A,76))
        u/=np.linalg.norm(u,axis=1,keepdims=True)
        th=signed(u)
        exact=from_words(th,7)
        assert np.max(abs(abs((exact*u).sum(-1))-1))<2.e-14
        for counts in COUNTS:
            z,level=plant(th,node_cost(th,np.ones(A)),counts)
            print(A,counts,sum(mixed_rank(z)),mixed_rank(z),flush=True)
