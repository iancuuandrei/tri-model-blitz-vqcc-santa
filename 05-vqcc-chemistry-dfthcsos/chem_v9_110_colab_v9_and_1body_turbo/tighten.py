# SPDX-License-Identifier: Apache-2.0
"""Optimize the dual scale. Only the displayed spectral feasibility and scalar
support matter for verification, convergence is unnecessary."""
import numpy as np,json
from lambda_floor_polish import context,read,pack,full,factors,FLOOR,ROOT
from pathlib import Path
def score(y,h,g0,d,k):
    lo,hi=np.linalg.eigvalsh(full(d))[[0,-1]]
    assert -1/k<=lo and hi<=2 and 0<k<=-g0/(2*FLOOR)
    yd=y@d
    support=k*(g0-FLOOR-h@d-.5*(yd@yd))
    return dict(k=float(k),D_min=float(lo),D_max=float(hi),support=float(support),
                lambda_lower=float(np.sqrt(FLOOR*(-g0+2*max(support,0.)))))
def optimize(y,h,g0,d):
    k=-g0/(2*FLOOR)
    best=score(y,h,g0,d,k)
    win=d.copy()
    if best['lambda_lower']>=46.918:return best,win
    for k in (3.,5.,8.,12.,16.,22.):
        old=x=d.copy()
        for i in range(310):
            v,V=np.linalg.eigh(full(x-(h+(y@x)@y)/7.5))
            nxt=pack((V*v.clip(-1/k+1e-10,2-1e-10))@V.T)
            x=nxt+(i/(i+3))*(nxt-old)
            old=nxt
        s=score(y,h,g0,old,k)
        print(k,s['lambda_lower'],flush=True)
        if s['support']>best['support']:best=s;win=old.copy()
        d=old
    return best,win
if __name__=='__main__':
    base,g0=context()
    answers={}
    for name in ['60','100','15_95_29','24_63_24']:
        _,u,w,o,_=read(ROOT/'checkpoints'/(name+'.npz'))
        y=factors(u,w)
        info,d=optimize(y,pack(base),g0,np.load('polish/'+name+'_dual.npy'))
        np.save('polish/'+name+'_scale.npy',d)
        answers[name]=info
        print(name,info,flush=True)
        Path('tight.json').write_text(json.dumps(answers,indent=2))
        del y
