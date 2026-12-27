# SPDX-License-Identifier: Apache-2.0
"""Integer recurrence for all three divisions. No compiled input."""
import numpy as np
from pathlib import Path
from functools import lru_cache

NMAX=3133452

def domain(x,m):
    k=(22-np.frexp(x)[1])//2
    n=x << (2*k)
    q=np.sqrt(n).astype(np.int64) >> (10-m)
    d=q*2+1
    delta=n-(d*d << (18-2*m))
    return k,n,d,delta

def div(r,d,m,top,s,g=2,rule=0,debug=False):
    """Signed floor digit string. g low wires left next to the signs."""
    power=s-m-2+g
    assert power>=0
    scale=top+power
    R=r<<power
    Q=np.zeros_like(R)
    for t in range(scale,g-3-m,-1):
        a=R<0
        Q=2*Q+1-2*a
        if t>=0: w=d<<t
        else:
            j=-t
            lo=d>>(j-1)&1
            prev=d>>(j-2)&1 if j>=2 else 1
            if j==1: cin=a
            elif j==2:
                ref=a
                cin=~a
            elif j in (3,4) or (rule==1 and j>4):cin=np.where(a==ref,prev,lo)
            elif j==5 and rule!=2:cin=lo|((a^ref)^prev)
            else:cin=lo
            w=(d>>j)+cin
        R=R-np.where(a,-w,w)
        if t<0:
            limit=1<<(t+m+2)
            if debug:
                bad=(R< -limit)|(R>=limit)
                print('wrap',t,bad.sum(),int(R.min()),int(R.max()))
            R=((R+limit)&(limit*2-1))-limit
    return Q-(R<0), R&((1<<g)-1)

def front(x,m,g1=2,g2=2,step=2,s1=None,rule=0,debug=False):
    k,n,d,a=domain(x,m)
    if s1 is None:s1=m+5
    s2=8+2*m-s1-(step.bit_length()-1)
    th,r1=div(a,d,m,19-2*m,s1,g1,rule,debug)
    ph,r2=div(~(th*2),d,m,26-m-s2-(step.bit_length()-1),s2-1,g2,rule,debug)
    return k,n,d,a,th,r1,ph,r2

def test(x,m,**cfg):
    k,n,d,a,th,r1,p,r2=front(x,m,**cfg)
    true_p=-a*(1<<(8+2*m))/(d*d)
    S=cfg.get('step',2)
    pp=(p+.5)*S
    real_n=(1<<27)*((d<<(9-m))/np.sqrt(n)-1)
    approx_n=(1<<27)*(1/np.sqrt(1-pp/(1<<26))-1)
    print(m,cfg,'p err', (pp-true_p).min(), (pp-true_p).max(),'N err',np.abs(approx_n-real_n).max(), 'range',p.min(),p.max(),flush=True)
    for shrink in [False,True]:
        reg=np.rint(approx_n-.5).astype(np.int64)
        if shrink:reg=(reg>>1)<<1
        Y,rem=div((1<<27)+reg,d,m,25-m,m,2,cfg.get('rule',0))
        target=(1<<36)/np.sqrt(n)
        er=(Y+.5-target)*(1<<24)/target
        print(' &~1',shrink,'ratio',np.abs(er).max(), 'bad',(np.abs(er)>1).sum(),'top',np.abs(Y-target).max(),np.max(reg),np.min(reg),'min/max',int(Y.min()),int(Y.max()),int(x[np.argmax(abs(er))]),flush=True)
if __name__=='__main__':
    import sys
    for m in (6,5):
        x=np.arange(1,NMAX+1,int(sys.argv[1]) if len(sys.argv)>1 else 1,dtype=np.int64)
        for g1,g2 in [(2,2),(3,2),(2,3),(3,3)]:
            test(x,m,g1=g1,g2=g2,debug=(g1==2 and g2==2))

