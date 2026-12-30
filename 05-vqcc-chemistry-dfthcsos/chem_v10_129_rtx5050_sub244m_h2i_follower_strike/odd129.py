# SPDX-License-Identifier: Apache-2.0
from project129 import *
def tryodd(p):
    ev=[]
    for arm in ['m2','t2']:
        q,e,w,o=source(arm)
        m=metrics(p,q,e,w,o)
        ev.append((m['e2_mHa'],arm))
    base=min(ev)[1]
    spec={j:16 for j in range(2,15,2)}
    for j in (9,11,13):
        guard(t)
        q,e,w,o=source(base)
        name='odd'+str(j)
        h=prices(p,q,e,w,o)
        q,loss=project(q,h,j,spec,20,129+j)
        spec[j]=20
        audit(q,spec,set(spec))
        log('projection',name=name,base=base,j=j,rank=20,L=12,**metrics(p,q,e,w,o))
        q,w=relock(p,name,q,e,w,spec)
        q,w=gridrun(p,q,e,w,spec,name,1)
        w=covariance(co.decode(q[N:],e).reshape(*w.shape[:2],N),w,w.shape[-1],p.target,4)
        w,o=co.gap_retract(p.chem,co.tensor(co.decode(q[N:],e),w),w,o)
        w,o=rotate(w,o,36)
        endpoint(p,name,q,e,w,o,spec,set(spec),4,.005)
        base=name
        flush()
