# SPDX-License-Identifier: Apache-2.0
"""Fold the smallest three inputs into the k=8 dispatch interval.
Derive a replacement numerator from a phase target, with exact integer rounding.
"""
from functools import lru_cache
import numpy as np
from numeric import frontend, main, reference
from hsearch import spec
# Shifts in eighth-turns for x=1,2,3.
def offset(x):
    return np.where(x==1,6,np.where(x==2,4,np.where(x==3,3,0)))
def choices():
    x=np.arange(1,4,dtype=np.int64)
    t,_=reference(x)
    goal=(t-(offset(x).astype(np.uint64)<<61)).astype(np.int64)
    # y = 2^34/d, with y in units of 2^-28.
    q=np.array([(1<<70)//int(g)//2 for g in goal],dtype=np.int64)
    h=spec(8,13,4,-3,0)
    out=[]
    for qi,gi in zip(q,goal):
        p0=(int(gi)*(2*int(qi)+1)//(1<<43)-(1<<27))//2
        p=np.arange(max(-262144,p0-1200),min(262144,p0+40),dtype=np.int64)
        u=2*p+h[(p>>7)+2048]
        y,r=main(qi,u)
        err=(y<<36)-gi
        ix=(np.abs(err)<(8<<36))&(u<524288)&(u>=-524288)&((u^p)>=0)&(y<1<<26)
        out.append([(int(qi),int(z),int(w),int(d),int(m)) for z,w,d,m in zip(p[ix],y[ix],r[ix],err[ix])])
    return out

@lru_cache(None)
def targets():
    # Keep x=1 distinct from x=4,16,64, which have the same normalized x.
    result=[]
    k,q,p=frontend(np.array([4,16,64],dtype=np.int64))
    reserved=set(map(int,p^np.array([0,1,3,2])[k-7]))
    for i,opts in enumerate(choices()):
        opts=[a for a in opts if i or a[1] not in reserved]
        result.append(min(opts,key=lambda t:(abs(t[-1]),t[1]))[:2])
    return tuple(result)
def adjust(x,k,q,p):
    k=k.copy();q=q.copy();p=p.copy()
    p^=np.array([0,1,3,2])[np.maximum(0,k-7)]
    for j,(qi,pi) in enumerate(targets(),1):
        m=x==j
        k[m]=8;q[m]=qi;p[m]=pi
    return k,q,p
@lru_cache(None)
def patches():
    x=np.arange(1,4,dtype=np.int64)
    k,q,p=frontend(x)
    mask=(1<<19)-1
    old=[int(((u^2)&mask)|((v&127)<<19)) for u,v in zip(p,q)]
    new=[int((u&mask)|((v&127)<<19)) for v,u in targets()]
    assert old[0]==new[0]
    masks=[]
    for j in [1,2]:
        for w in range(1,1<<12):
            if all(bool((w&z).bit_count()%2)==(i==j) for line in (old,new) for i,z in enumerate(line)):
                masks.append(w);break
        else:raise ValueError('no preserved projections')
    return [(w,a^b) for w,a,b in zip(masks,old[1:],new[1:])]
if __name__=='__main__':print(targets(),patches())
