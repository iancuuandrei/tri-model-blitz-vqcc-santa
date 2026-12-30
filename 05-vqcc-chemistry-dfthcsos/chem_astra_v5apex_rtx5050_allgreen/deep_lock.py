# SPDX-License-Identifier: Apache-2.0
"""A longer partial-lock experiment with feasibility preserved at every wave."""
from apex import np,STEP,splitmass
from v5_guided import _sig
from relock import angular_costs

def focused(engine,book,probe):
    w=book.w.copy()
    th=_sig(book.q[76:])*STEP
    sub=splitmass(book.tree)
    h=angular_costs(th,w,book.tree,sub)
    idx=np.argpartition(-h.ravel(),round(.034*h.size))[:round(.034*h.size)]
    locked=np.zeros_like(th,bool);locked.ravel()[idx]=True
    # Protect the hard chart boundary, where the next angle would require
    # sign propagation through another constrained word.
    locked|=((th/STEP<=-31.9999)|(th/STEP>=30.9999))&(h>np.quantile(h,.50))
    z=book.project(th,h,locked)
    n0=int(locked.sum())
    engine.log('entry_mask',locked=n0,free=locked.size-n0)
    for it,rho in enumerate((.014,.0035)):
        cutoff=max(np.quantile(h[~locked],.97),1e-22)
        engine.bind(_sig(z)*STEP,rho*h*(h/(h+cutoff))**2*(~locked))
        th,w,_=engine.solve(th,w,1150,'settle_book',locked=locked,check=it==0)
        h=angular_costs(th,w,book.tree,sub)
        z=book.project(th,h,locked)
    sizes=np.rint(np.r_[np.geomspace(n0,.17*locked.size,107)[1:],
                  np.geomspace(.17,1.,57)[1:]*locked.size]).astype(int)
    assert np.all(np.diff(sizes)>0) and sizes[0]>n0
    prev=n0
    for j,count in enumerate(sizes,1):
        # Each committed subset comes from one feasible joint projection.
        target=_sig(z)*STEP
        priority=h/(1.+8*((th-target)/STEP)**2)
        priority[locked]=-1.
        ids=np.argpartition(-priority.ravel(),count-prev-1)[:count-prev]
        locked.ravel()[ids]=True
        th[locked]=target[locked]
        prev=int(count)
        tau=max(float(priority.ravel()[ids].min()),1e-24)
        rate=np.clip(.009*(count/locked.size/.035)**.82,.002,.25)
        engine.bind(target,rate*h*(h/(h+tau))**1.5*(~locked))
        n=144 if j<=106 else 88
        if j==len(sizes):n=900
        th,w,it=engine.solve(th,w,n,'focus_book',locked=locked)
        h=angular_costs(th,w,book.tree,sub)
        z=book.project(th,h,locked)
        if j==1 or j%20==0 or j==len(sizes):
            probe(j,z,w)
    assert locked.all() and np.max(np.abs(th-_sig(z)*STEP))<1e-9
    return z,w
