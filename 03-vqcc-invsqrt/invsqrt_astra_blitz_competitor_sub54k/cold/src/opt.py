# SPDX-License-Identifier: Apache-2.0
"""Exact-domain restricted minimax phase fit. No independent bias variable."""
import numpy as np
import warnings, math
from model import *

def fit(w,k,tar,tol,n=33,mask=None,junk=0,phase=None,fast=False):
    from scipy.optimize import linprog,OptimizeWarning
    stop=33-n
    w=(w.astype(np.int64)<<k)
    # The high word, up to three exact phase gates, is wrapped modulo a turn.
    bits=w|junk
    if mask is None: mask=(1<<33)-(1<<stop)
    if phase is None:phase=(bits&~((1<<stop)-1)).astype(np.uint64)<<28
    # Subtract constants introduced by negative-angle complemented controls.
    base=(phase+np.uint64(1<<61)-tar-np.uint64((mask<<28)%(1<<64))).view(np.int64)
    feats=(bits^mask)>>stop
    assert np.abs(base).max()<2**49
    loss=tol-np.abs(base)
    cuts=set(np.argpartition(loss,256)[:256])|set(range(256))|set(np.linspace(0,len(loss)-1,128,dtype=int))
    idx=np.arange(n)
    unit=2**26
    for it in range(40):
        ids=np.array(sorted(cuts))
        B=((feats[ids,None]>>idx)&1).astype(float)
        A=np.vstack([B,-B])
        rhs=np.r_[tol[ids]-base[ids],tol[ids]+base[ids]]/unit
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',OptimizeWarning)
            r=linprog(np.r_[np.zeros(n),-1.0],A_ub=np.c_[A,np.ones(len(A))],b_ub=rhs,bounds=(None,None),method='highs-ds',options={'threads':1,'parallel':False})
        assert r.success,r.message
        ub=-r.fun*unit
        if fast and ub<0:return dict(upper=ub)
        delta=np.rint(r.x[:n]*unit).astype(np.int64)
        residual=base.copy()
        for start in range(0,n,8):
            part=delta[start:start+8]
            lut=(((np.arange(256)[:,None]>>np.arange(len(part)))&1)@part)
            residual+=lut[(feats>>start)&255]
        gap=tol-np.abs(residual)
        margin=int(gap.min())
        if margin>=ub-n-2:
            cost=n/4*(.56*math.log2(2**64*n/(math.pi*margin))+5.3) if margin>0 else None
            return dict(margin=margin,upper=ub,rot=n,charge=cost,ratio=float(np.max(np.abs(residual)/tol)),
                        worst=int(np.argmax(np.abs(residual)/tol)+1),minimum=int(np.argmin(gap)+1),
                        angles=[int(a)+(-1 if mask>>i&1 else 1)*(1<<(28+i)) for i,a in enumerate(delta,start=stop)],
                        mask=int(mask),iters=it+1,rows=len(cuts))
        candidates=np.flatnonzero(gap<ub-n-2)
        cuts.update(candidates[np.argpartition(gap[candidates],min(160,len(candidates)-1))[:160]])
    raise RuntimeError('No convergence')

def scan():
    from time import time
    x=np.arange(1,LIMIT+1,dtype=np.int32)
    tar,tol=target(x)
    for f in (4,5):
        for a,b in [('m','m'),('r','m')]:
            k,q,_,_,p,*_=front(x,f,a,b)
            for cb in (5,4):
                t=np.arange(-2048,2048)
                for off in (-5,-4):
                    C=pair(t,cube=cb,off=off)
                    u=2*p+C[(p>>7)+2048]
                    y,v=main(q,u)
                    print(f,a,b,cb,off,u.min(),u.max(),y.min(),y.max(),flush=True)
                    for nrot in (33,32):
                        res=fit(y,k,tar,tol,n=nrot,fast=True)
                        print(nrot,{z:r for z,r in res.items() if z!='angles'},flush=True)
if __name__=='__main__':scan()


