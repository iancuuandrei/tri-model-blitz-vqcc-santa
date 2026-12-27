# SPDX-License-Identifier: Apache-2.0
"""Select buildable DD approximations by testing actual tapered words and router observables."""
import sys,itertools,json,math
from arithmetic import *
from angles import lp
from polynomial_dd import derive, values
from router import observable

def probe(m):
    x=np.r_[np.arange(1,16385),np.random.default_rng(42).integers(16385,N+1,96000)]
    target,tol=reference(x)
    k,d,a,p=front(x,m)
    print(m,a.min(),a.max(),p.min(),p.max(),flush=True)
    for L,g in ([(7,0),(7,1),(6,0),(6,1),(8,0),(8,1)] if m==6 else [(8,0),(8,1),(7,0),(7,1)]):
        cfg=derive(m,L,g)
        H=values(cfg)
        H0=H
        b=1<<(26-m)
        trial=[]
        for code in [(0,1,2,3),(0,0,0,0),(0,1,3,2),(0,2,3,1),(0,2,1,3),(0,3,1,2),(0,3,2,1)]:
            z=p[:255]
            for r in [9,0,4]:
                for off in range(-5*(1<<g),5*(1<<g)+1):
                    C=values(dict(cfg,bias=cfg['bias']+off)) if False else None
                    if not trial and False:print(C)
                    if code==(0,1,2,3) and r==9:
                        if off==-5*(1<<g):tab={}
                        tab[off]=values(dict(cfg,bias=cfg['bias']+off))
                    C=tab[off]
                    u=(2*z+C[(z>>(L-1))+len(H)//2])^np.array(code)[k[:255]-7]
                    if u.max()>=b or u.min()< -b:continue
                    y,rem=main(d[:255],m,u,r)
                    w=observable(y,k[:255])
                    err=((w.astype(np.uint64)<<28)-target[:255]).view(np.int64)
                    v=abs(err)/tol[:255]
                    trial.append((float(v.max())+.35*float(np.quantile(v,.975)),abs(off),r,off,code))
        print('try',m,L,g,len(cfg['terms']),len(trial),flush=True)
        seen=set();passed=False
        for merit,_,r,off,code in sorted(trial):
            if (r,off,code==(0,0,0,0)) in seen:continue
            seen.add((r,off,code==(0,0,0,0)))
            if len(seen)>12:break
            z=p.copy()
            C=tab[off]
            u=2*z+C[(z>>(L-1))+len(C)//2]
            u[:255]^=np.array(code)[k[:255]-7]
            if u.max()>=b or u.min()< -b:continue
            y,rem=main(d,m,u,r)
            w=observable(y,k)
            if np.any((y>=1<<26)|(y<1<<25)):continue
            res=lp(w,target,tol,33,fast=True)
            print('candidate',L,g,off,r,code,merit,res['bound'],u.min(),u.max(),flush=True)
            if res.get('margin',-1)>0:
                spec=dict(cfg,offset=off,bias=cfg['bias']+off,code=code,rule=r)
                Path(f'tmp/pass_{m}_{L}_{g}.json').write_text(json.dumps(spec,indent=2))
                passed=True
                if sum(code):break
        if passed:print('FOUND',m,L,g,flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:probe(int(arg))
