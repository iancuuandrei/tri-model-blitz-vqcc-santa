# SPDX-License-Identifier: Apache-2.0
from sieve import *
from math import comb
from itertools import combinations,permutations

def series(m,cr,L,g=1,deg=4,clock=None,trim=0):
    # Walsh expansion at the midpoint of each high slice.
    b=27-m-L
    t=np.arange(-(1<<(b-1)),1<<(b-1),dtype=np.int64)
    x=(t+.5)*(2.**(L-27))
    fac=[0,0,1,1,1,1] if cr else [0,0,1.5,2.5,35/8,63/8]
    y=sum(fac[i]*x**i for i in range(2,deg+1))*(2.**(27+g))
    a=np.roll(y,len(t)//2)
    for i in range(b):
        z=a.reshape(-1,2,1<<i)
        h=z[:,0,:].copy();w=z[:,1,:].copy()
        z[:,0,:]=(h+w)*.5
        z[:,1,:]=(h-w)*.5
    k=np.rint(-2*a).astype(i64)
    km={int(i):int(k[i]) for i in np.flatnonzero(k) if i and (not clock or (i&-i)>=1<<(b-clock) or int(i).bit_count()==2)}
    # Optionally omit small tail coefficients.
    if trim:km={i:v for i,v in km.items() if abs(v)>trim or i.bit_count()==2}
    h=sum(v*((np.bitwise_count((t&i).astype(np.uint32))&1).astype(i64)) for i,v in km.items())
    bias=int(np.rint(np.mean(y-h)))
    return t,h,bias,km,y

def table(m,cr,L,g,off,par,clock=None,trim=0):
    t,h,bias,km,y=series(m,cr,L,g,clock=clock,trim=trim)
    val=(h+bias+off)>>g
    if par:val^=(val^t^(par-1))&1
    return val,km,bias+off

def probe(s,par=1,log=True):
    m,cr,f1,f2,f,mo1,mo2=s
    ch=Chart(*s)
    # Search class codes on all 255 affected x then score the full domain.
    from itertools import permutations
    codes=[[0,*p] for p in permutations([1,2,3])]
    modes=[0,4]
    def run(L,g,par):
        results=[]
        t,h,bias,km,y=series(m,cr,L,g)
        for off in range(-4*(1<<g),3*(1<<g)):
            H=(h+bias+off)>>g
            if par:H^=(H^t^(par-1))&1
            r0=H.min()
            i=255
            k=ch.k[:i].astype(i64)
            d=ch.d[:i].astype(i64)
            for code in codes:
                P=(ch.orig^np.asarray(code)[k-7])<<(5-f)
                U=P+H[(P>>L)+(len(t)>>1)]
                for mode in modes:
                    Y,R=main(d,m,U,27,mode)
                    if Y.max()>=1<<26 or U.max()>=(1<<(26-m)):continue
                    V,E=basis(Y,k)
                    err=(E-ch.target[:i]).view(i64)/ch.tol[:i]
                    worst=np.max(abs(err-np.median(err)))
                    results.append((round(worst,6),abs(off),off,code,mode))
        passed=0
        best=-1e30
        for merit,_,off,code,mode in sorted(results)[:26]:
            H=(h+bias+off)>>g
            if par:H^=(H^t^(par-1))&1
            ch.code(code)
            ch.prepare(H,L,mode=mode)
            if ch.bady or ch.range[1]>=(1<<(26-m)):continue
            r,_=ch.fit(33,free=True)
            score=r.get('margin',r['upper'])
            if score>best:
                best=score
                print('attempt',s,L,g,par,off,code,mode,score,merit,'terms',len(km),'C',H.min(),H.max(),flush=True)
            if score>0:
                tag=f'analysis/pass_{m}_{cr}_{L}_{g}_{par}_{f}.json'
                row=dict(s=s,L=L,g=g,par=par,off=off,code=code,mode=mode,score=int(score),C=[int(H.min()),int(H.max())])
                Path(tag).write_text(json.dumps(row,indent=2))
                return row
        return None
    for L,g in ([(8,0),(8,1),(7,1),(7,2),(7,0)] if m==6 else [(7,1),(7,2),(6,2),(6,1),(7,0)]):
        ok=run(L,g,par)
        if ok:print('FOUND',ok,flush=True)
        if ok and g<=1:return
if __name__=='__main__':
    for job in sys.argv[1:]:
        m,cr,f1,f2,f=map(int,job[:5])
        probe([m,cr,f1,f2,f,0,0],int(job[5]))
