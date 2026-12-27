# SPDX-License-Identifier: Apache-2.0
"""Alternate quantized one-body row descent and a smooth offset solve. Always re-match rows."""
import numpy as np
from scipy.optimize import linear_sum_assignment,minimize
from chem import N,step,i,j,scale,square,problem,factors,decode
from finish import one,metrics
from pathlib import Path
import json

def reassess(t,e,h):
    u=decode(t*step,e)
    d,Q=np.linalg.eigh(h)
    a,b=linear_sum_assignment(-np.abs(u@Q))
    mu=np.empty_like(d);mu[a]=d[b]
    residual=u.T@(mu[:,None]*u)-h
    return np.linalg.norm(residual),residual,mu,u

def descent(t,e,h,iters):
    best,R,d,u=reassess(t,e,h)
    for k in range(iters):
        # Rotating one angle scales its parent and child subtrees. Computing the
        # whole set from paths retains the correct derivative at zero amplitude.
        v=np.zeros((N,2*(N-1),N))
        v[...,0]=1.
        for n,(a,b) in enumerate(e):
            th=np.broadcast_to(t[:,n,None],(N,2*(N-1)))
            co=np.broadcast_to(np.cos(t[:,n,None]*step),th.shape).copy()
            si=np.broadcast_to(np.sin(t[:,n,None]*step),th.shape).copy()
            alts=(t[:,n,None]+np.array([-1,1]))*step
            co[:,2*n:2*n+2]=np.cos(alts);si[:,2*n:2*n+2]=np.sin(alts)
            v[...,b]=v[...,a]*si;v[...,a]*=co
        dv=v-u[:,None,:]
        norm2=np.sum(dv**2,axis=-1)
        gain=2*d[:,None]*np.sum((dv@R)*(v+u[:,None,:]),axis=-1)+d[:,None]**2*(2*norm2-.5*norm2**2)
        idx=gain.argmin(1)
        rows=np.argsort(gain.min(1))
        count=int(np.sum(gain.min(1)<-1.e-16))
        while count:
            r=rows[:count]
            trial=t.copy()
            trial[r,idx[r]//2]=(trial[r,idx[r]//2]+(idx[r]%2)*2-1)%128
            err,Rn,dn,un=reassess(trial,e,h)
            if err<best:
                t=trial;best=err;R=Rn;d=dn;u=un
                break
            count//=2
        if not count:break
    return t

def fit(name):
    z=dict(np.load(name+'_numeric.npz'))
    ref=problem();e=z['tree_edges']; w=z['W'];o=z['H2_I']-w.sum(1)
    t=z['angle_words'][:N].copy()
    x=factors(z['U'],w)
    h=ref['h']
    def shifted(o):return h-square(o.ravel()@x)
    initial=reassess(t,e,shifted(o))[0]
    for cycle in range(3):
        t=descent(t,e,shifted(o),15)
        u=decode(t*step,e)
        def obj(o):
            h1=shifted(o)
            err,g,d,Q=one(u,h1)
            sm=np.hypot(d,1.e-7)
            gap=float(ref['const'])+sm.sum()-d.sum()+.5*(o@o)
            excess=max(0.,3.91492-gap)
            grad=o-x@(((Q*(d/sm-1))@Q.T)[i,j]*scale)
            return .5*err**2+.0002*gap+excess**2, -x@(g[i,j]*scale)+(.0002-2*excess)*grad
        old=reassess(t,e,shifted(o))[0]
        attempt=minimize(obj,o.ravel(),jac=True,method='L-BFGS-B',options={'maxiter':55,'gtol':1.e-9,'ftol':1.e-13}).x.reshape(o.shape)
        if reassess(t,e,shifted(attempt))[0]<old:o=attempt
    z['angle_words'][:N]=t
    z['H2_I']=o+w.sum(1)
    m=metrics(decode(z['angle_words']*step,e),w,o,**ref)
    print(name,initial,m,flush=True)
    assert m['error_1']<=initial+1.e-12
    np.savez(name+'_polish.npz',**z)
    return dict(name=name,initial_e1=float(initial),**m)

if __name__=='__main__':
    results=[fit(name) for name in ('near44','near50','near51','near48')]
    Path('onebody.json').write_text(json.dumps(results,indent=2)+'\n')
