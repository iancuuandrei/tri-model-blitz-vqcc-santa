# SPDX-License-Identifier: Apache-2.0
"""Select buildable DD approximations by testing actual tapered words and router observables."""
import sys,itertools,json,math
from arithmetic import *
from angles import lp
from polynomial_dd import derive, values
from router import observable

def probe(m):
    x=np.arange(1,N+1)
    target,tol=reference(x)
    k,d,a,p=front(x,m)
    print(m,a.min(),a.max(),p.min(),p.max(),flush=True)
    for L,g in [(15-m,0),(14-m,0),(14-m,1),(13-m,1),(13-m,0),(15-m,1)]:
        cfg=derive(m,L,g)
        H=values(cfg)
        H0=H
        b=1<<(26-m)
        trial=[]
        for code in [(0,*perm) for perm in itertools.permutations([1,2,3])]:
            z=p[:255]^np.array(code)[k[:255]-7]
            for r in [0,9,4]:
                for off in range(-5*(1<<g),5*(1<<g)+1):
                    C=values(dict(cfg,bias=cfg['bias']+off)) if False else None
                    if not trial and False:print(C)
                    if code==(0,1,2,3) and r==0:
                        if off==-5*(1<<g):tab={}
                        tab[off]=values(dict(cfg,bias=cfg['bias']+off))
                    C=tab[off]
                    u=2*z+C[(z>>(L-1))+len(H)//2]
                    if u.max()>=b or u.min()< -b:continue
                    y,rem=main(d[:255],m,u,r)
                    w=observable(y,k[:255])
                    err=((w.astype(np.uint64)<<28)-target[:255]).view(np.int64)
                    v=abs(err)/tol[:255]
                    trial.append((float(v.max())+.35*float(np.quantile(v,.975)),abs(off),r,off,code))
        print('try',m,L,g,len(cfg['terms']),len(trial),flush=True)
        seen=set();passed=False
        for merit,_,r,off,code in sorted(trial):
            if (r,off) in seen:continue
            seen.add((r,off))
            if len(seen)>8:break
            z=p.copy();z[:255]^=np.array(code)[k[:255]-7]
            C=tab[off]
            u=2*z+C[(z>>(L-1))+len(C)//2]
            if u.max()>=b or u.min()< -b:continue
            y,rem=main(d,m,u,r)
            w=observable(y,k)
            if np.any((y>=1<<26)|(y<1<<25)):continue
            res=lp(w,target,tol,33,fast=True)
            print('candidate',L,g,off,r,code,merit,res['bound'],u.min(),u.max(),flush=True)
            if res.get('margin',-1)>0:
                spec=dict(cfg,offset=off,bias=cfg['bias']+off,code=code,rule=r)
                Path(f'tmp/pass_{m}_{L}_{g}.json').write_text(json.dumps(spec,indent=2))
                passed=True;break
        if passed:print('FOUND',m,L,g,flush=True)
if __name__=='__main__':probe(int(sys.argv[1]))
