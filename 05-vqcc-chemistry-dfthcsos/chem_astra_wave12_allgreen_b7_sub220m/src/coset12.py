# SPDX-License-Identifier: Apache-2.0
"""Exact nearest-coset solve for each pair of batches, joint assignment of all banks."""
from packing12 import *
def assign_many(q,amp,mu1,mu2,groups,ks,seed,iters,rel,counts):
    rng=np.random.default_rng(seed)
    N=len(q);h,l=map9(N); H=int(h.max())+1
    energy=2*(np.pi/64)**2*(rel*mu1**2+2*mu2**2)[:,None]*amp**2
    exps=np.arange(5)
    options=(np.arange(32)[:,None]>>exps)&1
    weights=[];picks=[];checks=[];shapes=[];high=[];low=[]
    for k,nc in zip(ks,counts):
        # Columns encode syndrome contributions. Every non-zero syndrome
        # can select the cheaper side of each matched Givens pair.
        codes=np.array([[0]*5,[1]*5,[1,1,2,2,3],[1,2,4,3,7],[1,2,4,8,15],[1,2,4,8,16]][nc])
        rng.shuffle(codes);checks.append(codes.tolist())
        ids=5*(k-1)+exps
        base=np.bitwise_xor.reduce(((q[:,ids]^q[:,ids+5])&1)*codes,axis=1)
        cols=ids+5*(energy[:,ids+5]<energy[:,ids])
        costs=energy[np.arange(N)[:,None],cols]
        choices=costs@options.T
        cword=np.bitwise_xor.reduce(options*codes,axis=1)
        m=1<<nc
        best=np.empty((N,m),np.int64)
        for t in range(m):
            valid=np.flatnonzero(cword==t)
            best[:,t]=valid[choices[:,valid].argmin(1)]
        pick=best[np.arange(N)[:,None],np.arange(m)^base[:,None]]
        weights.append(choices[np.arange(N)[:,None],pick]**.81)
        picks.append((pick,cols));shapes.append(m)
        high.append(rng.integers(m,size=H));low.append(rng.integers(m,size=9))
    best=None;order=np.arange(N)
    for it in range(iters):
        goal=[a[h]^b[l] for a,b in zip(high,low)]
        for start,end in groups:
            tmp=sum(w[start:end,g[start:end]] for w,g in zip(weights,goal))
            ii,jj=linear_sum_assignment(tmp)
            order[jj+start]=ii+start
        err=sum(w[order,g].sum() for w,g in zip(weights,goal))
        if best is None or err<best[0]:best=err,order.copy(),goal,[x.tolist()for x in low],[x.tolist()for x in high]
        for j,m in enumerate(shapes):
            for x,y,P,Q in [(h,l,high[j],low[j]),(l,h,low[j],high[j])]:
                vals=np.zeros((len(P),m))
                np.add.at(vals,x,weights[j][order[:,None],Q[y,None]^np.arange(m)])
                P[:]=vals.argmin(1)
            if it%6==5:
                idx=rng.choice(H,25,False);high[j][idx]=rng.integers(m,size=len(idx))
    error,order,goal,low,high=best
    rows=[];cols=[]
    for g,(pick,c) in zip(goal,picks):
        u,v=np.nonzero(options[pick[order,g]])
        rows.append(u);cols.append(c[order[u],v])
    ri=np.concatenate(rows);ci=np.concatenate(cols)
    return error,order,ri,ci,dict(k=ks,counts=counts,checks=checks,seed=int(seed),edits=len(ri),live=int(np.sum(amp[order[ri],ci]>0)),
        estimated_mHa=float(1000*np.sqrt(energy[order[ri],ci].sum())),low=low,high=high)
def tune(src,dst,pattern,runs=2,iters=14,rel=1.):
    counts=list(map(int,pattern));assert len(counts)==7
    return packing(src,dst,[2,4,6,8,10,12,14],runs,iters,rel,lambda *a:assign_many(*a,counts))
if __name__=='__main__':
    for job in sys.argv[1:]:
        src,dst,pattern,*cfg=job.split(':')
        tune(src,dst,pattern,*map(int,cfg))
