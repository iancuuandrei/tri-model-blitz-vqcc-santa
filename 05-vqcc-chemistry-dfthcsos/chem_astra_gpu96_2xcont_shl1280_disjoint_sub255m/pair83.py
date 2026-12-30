# SPDX-License-Identifier: Apache-2.0
"""Direct XOR pricing for disjoint ten-word edges at m=20 or 21.
For each admissible destination sign vector, eliminate BOTH anchors in one
trellis instead of forming a bank of pairwise 1024 x 1024 tag comparisons.
"""
from orientation import frame,planted_shift,controls,pure,SEED,colors,shift
from codes import solve
from transition import labels
from scipy.optimize import linear_sum_assignment
import numpy as np
import chain

def design(q,g,h,tree,w,chains,seed,rounds=10,tries=3,log=None):
    rng=np.random.default_rng(seed)
    n=len(q);r,b,c=w.shape;V=colors(n)[np.arange(n)//8]
    head,m,k=chain.envelope(chains);S=1<<k
    assert k<=12 and all(a['stop']==a['start']+2 for a in chains)
    npair=len(chains)
    groups=[]
    for start in [0,*range(76,n,b)]:
        size=76 if start==0 else b
        sl=slice(start,start+size)
        v,idx=np.unique(V[sl],return_inverse=True)
        price=np.memmap(log.path/f'price_{start}.bin',mode='w+',dtype='f4',shape=(len(v),size,npair,S))
        for p,col in enumerate(v):
            offset=shift([col]);post,d,_=frame(q[sl],tree,offset)
            x=post^offset
            for j,ch in enumerate(chains):
                sub=slice(ch['start']*5,ch['stop']*5)
                price[p,:,j]=solve(x[:,sub],(d*g[sl])[:,sub],h[sl,sub],np.asarray(ch['P']*2,'u2'),k,radius=63,floor=.02)
        if not start:price*=.45
        groups.append((sl,idx,price))
    if log:log('full_pair_prices',MB=sum(a.nbytes for _,_,a in groups)/1.e6)
    best=None
    for attempt in range(tries):
        high=rng.integers(S,size=((n+15)//16,npair),dtype='u2')
        low=rng.integers(S,size=(16,npair),dtype='u2')
        T=high[np.arange(n)//16]^low[np.arange(n)%16]
        chosen=np.empty((n,npair,S),'f4');trace=[]
        for it in range(rounds+1):
            order=np.arange(n);total=0.
            for sl,col,a in groups:
                local=np.arange(len(col))
                mat=sum(a[col[None,:],local[:,None],j,T[sl,j][None,:]].astype('f8') for j in range(npair))
                take=linear_sum_assignment(mat.T)[1]
                total+=mat[take,local].sum()
                chosen[sl]=a[col,take]
                order[sl]=sl.start+take
            if trace:assert total<=trace[-1]+1.e-10
            trace.append(total)
            if it<rounds:
                for j in range(npair):T[:,j]=labels(chosen[:,j],T[:16,j]^T[0,j],3)
        if log:log('full_pair_matching',attempt=attempt,trace=trace)
        if best is None or total<best[0]:best=total,order,T,trace
    del groups,chosen
    _,order,T,trace=best
    off=planted_shift(n);post,d,_=frame(q[order],tree,off);x=post^off
    tags=np.zeros((n,m),'u2')
    for j,ch in enumerate(chains):
        sub=slice(ch['start']*5,ch['stop']*5)
        x[:,sub],_=solve(x[:,sub],(d*g[order])[:,sub],h[order,sub],np.array(ch['P']*2,'u2'),k,T[:,j],63,.02)
        tags[:,2*j+1]=T[:,j]
    plans=chain.plans_of(chains,tags)
    pure(x^off);chain.check(x,plans)
    ww=w.reshape(-1,c)[order[76:]-76].reshape(w.shape)
    return x,ww,dict(order=order.tolist(),plans=plans,labels=tags.tolist(),chains=chains,trace=trace)


def one_pair_match(grid,H,tree,meta):
    """Match one-body rows with fixed low tags and optimize only four complete high banks."""
    from grouped import prices1
    import copy
    out=copy.deepcopy(meta);costs=[]
    g,h=prices1(grid,H,tree)
    v=colors(76)[np.arange(76)//8]
    colors_used,ix=np.unique(v,return_inverse=True)
    ch=out['chains'];head,m,k=chain.envelope(ch)
    assert all(c['stop']==c['start']+2 for c in ch)
    T=np.array(out['labels'],'u2')
    tags=np.stack([T[:76,j]^T[:76,j+1] for j in range(0,m,2)],1)
    for a in ch:
        lo=a['start'];idx=slice(5*lo,5*lo+10)
        C=[]
        for color in colors_used:
            off=shift([color]);post,d,_=frame(grid,tree,off)
            price=solve((post^off)[:,idx],(d*g)[:,idx],h[:,idx],np.array(a['P']*2,'u2'),k,radius=63,floor=.02)
            C.append(price.astype('f4'))
        costs.append(np.stack(C))
    x=np.arange(76);prev=1.e50
    for it in range(7):
        bill=sum(C[ix[None,:],x[:,None],tags[None,:,j]].astype('f8') for j,C in enumerate(costs))
        take=linear_sum_assignment(bill.T)[1]
        total=bill[take,x].sum()
        assert total<=prev+1.e-10
        if it==6 or prev==total:break
        prev=total
        for j,C in enumerate(costs):
            low=tags[:16,j]^tags[0,j]
            a=C[ix[:64],take[:64]].reshape(4,16,-1)
            totals=sum(a[:,b,np.arange(1<<k)^v] for b,v in enumerate(low))
            tags[:64,j]=(totals.argmin(1)[:,None]^low[None,:]).ravel()
    T[:76,::2]=0;T[:76,1::2]=tags
    out['labels']=T.tolist();out['plans']=chain.plans_of(ch,T);out['one_refit_order']=take.tolist()
    off=planted_shift(76)
    post,d,_=frame(grid[take],tree,off)
    x=chain.project(post^off,d*g[take],h[take],ch,T[:76],floor=.02)[0]
    chain.check(x,out['plans'])
    return x,out
