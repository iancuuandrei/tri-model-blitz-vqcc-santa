# SPDX-License-Identifier: Apache-2.0
"""Dual lower bound at fixed directions and block covariance."""
import numpy as np
from pathlib import Path
from lambda_floor_polish import context,read,pack,full,hprime,factors,FLOOR,ROOT
from scipy.optimize import minimize_scalar
import json
def bound(y,base,g0,o):
    h=pack(base)
    ev,V=np.linalg.eigh(hprime(y,o,base))
    p=pack(V[:,ev>0]@V[:,ev>0].T)
    # Any D in [0,2I] gives gap >= gd + ||o + Y D||^2/2.
    # Maximize the supporting plane of Tr(H+) over such ball bounds.
    yp=y@p
    a=np.linalg.norm(yp)
    d=np.load(ROOT/'context.npz')['d']
    good=0.
    ans=None
    for s in (0.,.005,.015,.04,.08):
        x=old=d.copy()
        for k in range(500):
            val,U=np.linalg.eigh(full(x-(h+(y@x-s*yp)@y)/7.5))
            nxt=pack((U*val.clip(1e-10,2-1e-10))@U.T)
            x=nxt+(k/(k+3))*(nxt-old)
            old=nxt
        yd=y@old
        gd=g0-h@old-.5*yd@yd
        intercept=p@h+yd@yp
        # uniform conservative bound up to the test value, then bisection
        lo,hi=np.sqrt(-g0*FLOOR),47.1
        for _ in range(60):
            target=(lo+hi)/2
            top=target**2/(-g0)
            pos=max(0.,intercept-a*np.sqrt(max(0.,2*(top-gd))))
            if target*target < FLOOR*(-g0+2*pos):lo=target
            else:hi=target
        def lb2(g):
            return g*(-g0+2*max(0.,intercept-a*np.sqrt(max(0.,2*(g-gd)))))
        top=47.1**2/(-g0)
        # 0.00001 Ha bins: price g at the left endpoint and evaluate
        # the decreasing support at the right. No minimizer assumptions.
        t=np.linspace(FLOOR,top,4001)
        l=np.sqrt(np.min(t[:-1]*(-g0+2*np.maximum(0.,intercept-a*np.sqrt(np.maximum(0.,2*(t[1:]-gd)))))))
        if l>good:
            good=l
            ans=dict(box_dual=float(gd),tilt=s,intercept=float(intercept),norm=float(a),
                     uniform_lower=float(lo),grid_lower=float(l),p_eigen=np.linalg.eigvalsh(full(p))[[0,-1]].tolist(),
                     d_eigen=np.linalg.eigvalsh(full(old))[[0,-1]].tolist())
            witness=(p,old)
    return ans,witness
if __name__=='__main__':
    base,g0=context()
    answers={}
    for name in ['60','100','15_95_29','24_63_24']:
        _,u,w,o,_=read(Path('polish')/(name+'.npz'))
        ans,(p,d)=bound(factors(u,w),base,g0,o)
        np.savez('polish/'+name+'_witness.npz',p=p,d=d)
        answers[name]=ans
        print(name,ans,flush=True)
        Path('bounds.json').write_text(json.dumps(answers,indent=2))
