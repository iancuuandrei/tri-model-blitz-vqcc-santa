# SPDX-License-Identifier: Apache-2.0
"""Exact one-body cell moves preserving every incident check."""
from one95 import *
from functools import lru_cache
def relax(h,q,edges,flex,rounds=5):
    q=q.copy()
    choices={k:kernel(flex.normal,k).astype('i2') for k in set(flex.widths) if k}
    probes=[]
    rng=np.random.default_rng(95461)
    touched=[np.unique(b) for b in edges.reshape(15,5,2)]
    for turn in range(rounds):
        v=decode(q,edges)
        er,eig,V,vals,perm=matched(h,v)
        old=np.vdot(er,er)
        moved=0
        for i in rng.permutation(N):
            K=flex.at(i)
            row=signed(q[i]); lam=vals[i]
            mat=lam*(er-lam*np.outer(v[i],v[i]))
            trig=q[i]*STEP; co=np.cos(trig);sn=np.sin(trig)
            a=np.eye(N)[0].copy()
            prefixes=[]
            for j,(u,b) in enumerate(edges):
                if j%5==0:prefixes.append(a.copy())
                a[u],a[b]=a[u]*co[j],a[u]*sn[j]
            R=np.eye(N)
            best=0;update=None
            for k in range(14,-1,-1):
                r=max(K.widths[k:k+2])
                sl=slice(5*k,5*k+5)
                if r:
                    active=touched[k]
                    base=row[sl]
                    d=(choices[r]^(base&7))
                    trials=d+8*np.rint((base-d)/8).clip(-4,3)
                    both=base+np.vstack((8*np.eye(5),-8*np.eye(5)))
                    trials=np.vstack((trials[1:],both[((both>=-32)&(both<=31)).all(1)]))
                    turns=(trials+K.g[i,sl])*STEP
                    c=np.cos(turns);s=np.sin(turns)
                    x=np.broadcast_to(prefixes[k][active],(len(c),len(active))).copy()
                    for j,(u,b) in enumerate(np.searchsorted(active,edges[sl])):
                        x[:,b]=x[:,u]*s[:,j]
                        x[:,u]*=c[:,j]
                    # Last five forward rotations cancel exactly from R after their turn.
                    F=R[active]
                    delta=x-F@v[i]
                    left=F@mat
                    costs=delta@(2*(left@v[i]))+np.sum((delta@(left@F.T))*delta,axis=1)
                    j=costs.argmin()
                    if costs[j]<best-1.e-14:
                        best=costs[j];update=sl,trials[j]-base
                for j in range(5*k+4,5*k-1,-1):
                    u,b=edges[j]
                    R[u],R[b]=co[j]*R[u]+sn[j]*R[b],co[j]*R[b]-sn[j]*R[u]
            if update is None:continue
            sl,diff=update
            trial=q[i].copy()
            trial[sl]=((q[i,sl].astype(int)+diff.astype(int))%128).astype('u1')
            v2=v.copy();v2[i]=decode(trial[None],edges)[0]
            rr,_,_,vv,_=matched(h,v2)
            if np.vdot(rr,rr)<np.vdot(er,er)-1.e-14:
                v=v2;er=rr;vals=vv;q[i]=trial;moved+=1
        probes.append(dict(moves=moved,before=np.sqrt(old)*1000,after=np.linalg.norm(er)*1000))
        if not moved:break
    return q,probes

