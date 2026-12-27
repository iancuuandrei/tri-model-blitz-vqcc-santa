# SPDX-License-Identifier: Apache-2.0
from arithmetic import *
from router import observable
from polynomial_dd import *
from angles import lp
import sys
def run(m,tests):
    x=np.arange(1,N+1)
    target,tol=reference(x)
    k,d,a,p=front(x,m)
    print(m,a.min(),a.max(),p.min(),p.max(),flush=True)
    for L,g,off,code in tests:
        c=derive(m,L,g)
        c['bias']+=off
        C=values(c)
        u=2*p+C[(p>>(L-1))+len(C)//2]
        u[:255]^=np.array(code)[k[:255]-7]
        print('try',m,L,g,off,code,int(u.min()),int(u.max()),flush=True)
        if u.max()>=1<<(26-m):continue
        y,r=main(d,m,u,9)
        assert np.all((y<1<<26)&(y>=1<<25))
        w=observable(y,k)
        z=lp(w,target,tol,33,fast=True)
        print('result',z['bound'],z.get('margin'),flush=True)
        if z.get('margin',-1)>0:
            s=dict(c,offset=off,code=list(code),rule=9,fit=z)
            Path(f'tmp/full_{m}_{L}_{g}_{off}.json').write_text(json.dumps(s,indent=2))
if __name__=='__main__':
    A=(0,1,3,2);B=(0,1,2,3)
    run(7,[(8,1,-3,A),(7,1,1,A),(8,1,-2,B)])
    run(6,[(8,1,0,B),(7,1,2,A),(6,1,1,A),(7,1,1,A),(6,1,0,A)])
