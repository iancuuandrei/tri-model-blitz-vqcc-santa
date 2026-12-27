# SPDX-License-Identifier: Apache-2.0
"""Search the direct 5-bit slices with alternate class codes and additional guard precision."""
from search import *
from predict import run

def search():
 m=5
 for f1,f2,L,g in [(5,2,7,1),(5,2,6,1),(5,3,7,1),(5,3,6,1),(6,3,7,1),(6,3,6,1)]:
    ch=Chart(m,0,f1,f2,4)
    t,h,bias,km,y=series(m,0,L,g)
    opts=[]
    for off in range(-8,8):
        H=(h+bias+off)>>g
        H^=(H^t)&1
        pad=max(0,-int(H.min())); ext=3<<(27-m-L-2); H+=pad*(1-(((t>> (27-m-L-2))^(t>>(27-m-L-1)))&1))
        for perm in permutations([1,2,3]):
            code=[0,*perm]
            ch.code(code)
            n=255;p=ch.p[:n]*2;k=ch.k[:n].astype(i64)
            U=p+H[(p>>L)+len(t)//2]
            for md in [0,4]:
                Y,_=main(ch.d[:n].astype(i64),m,U,mode=md)
                if Y.max()>=(1<<26) or U.max()>=(1<<21):continue
                V,E=basis(Y,k)
                err=(E-ch.target[:n]).view(i64)/ch.tol[:n]
                opts.append((float(np.max(abs(err-np.median(err)))),off,code,md,pad))
    print(ch.spec,L,g,'options',len(opts),flush=True)
    best=-1e30
    for _,off,code,md,pad in sorted(opts)[:20]:
        H=(h+bias+off)>>g
        H^=(H^t)&1
        H+=pad*(1-(((t>>(27-m-L-2))^(t>>(27-m-L-1)))&1)); ch.code(code);ch.prepare(H,L,mode=md)
        if ch.bady or ch.range[1]>=1<<21:continue
        r,_=ch.fit(33,free=True)
        if r['upper']>best:
            best=r['upper'];print('best',off,code,md,best,flush=True)
        if r.get('margin',-1)<=0:continue
        R=[ch.opt(nr,False) for nr in [33,32,31]]
        good=[a for a in R if a.get('margin',-1)>0]
        if not good: continue
        row=dict(s=ch.spec,L=L,g=g,par=1,off=off,code=code,mode=md,score=int(best),C=[int(H.min()),int(H.max())],angles=min(good,key=lambda r:r['charge']),trials=R,terms={**km,ext:km[ext]-(pad<<g)},bias=bias+off+(pad<<g))
        path=Path(f"analysis/sel50{f1}{f2}_{L}{g}.json")
        path.write_text(json.dumps(row,indent=2))
        run(path)
        if Path(str(path).replace('sel','plan')).exists():return
if __name__=='__main__':search()

