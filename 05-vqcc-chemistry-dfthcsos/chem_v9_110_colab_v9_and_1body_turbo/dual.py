# SPDX-License-Identifier: Apache-2.0
"""A checkable lower bound for all offsets and orthogonal copy gauges."""
from pathlib import Path
from lambda_floor_polish import context,read,pack,full,factors,FLOOR,ROOT
import numpy as np,json
def check(d,y,base,g0):
    k=-g0/(2*FLOOR)
    spec=np.linalg.eigvalsh(full(d))
    assert -1/k<=min(spec) and max(spec)<=2
    v=y@d
    support=k*(g0-FLOOR-pack(base)@d-.5*(v@v))
    return dict(k=float(k),D_min=float(min(spec)),D_max=float(max(spec)),support=float(support),
                lambda_lower=float(np.sqrt(FLOOR*(-g0+2*max(support,0.)))))
def solve(y,base,g0):
    h=pack(base)
    k=-g0/(2*FLOOR)
    old=x=np.load(ROOT/'context.npz')['d']
    best=-1e30
    for i in range(1600):
        val,V=np.linalg.eigh(full(x-(h+(y@x)@y)/7.5))
        nxt=pack((V*val.clip(-1/k+1e-10,2-1e-10))@V.T)
        x=nxt+(i/(i+3))*(nxt-old)
        old=nxt
        if (i+1)%50==0:
            s=check(old,y,base,g0)['support']
            if s>best:
                best=s
                d=old.copy()
    return d
if __name__=='__main__':
    base,g0=context()
    answers={}
    for name in ['60','100','15_95_29','24_63_24']:
        _,u,w,o,_=read(ROOT/'checkpoints'/(name+'.npz'))
        y=factors(u,w)
        d=solve(y,base,g0)
        np.save('polish/'+name+'_dual.npy',d)
        info=check(d,y,base,g0)
        print(name,info,flush=True)
        answers[name]=info
        Path('dual.json').write_text(json.dumps(answers,indent=2))
        del y
