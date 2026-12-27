"""Direct phase digits by changing between consecutive reciprocal-square thresholds."""
from common import *
from functools import lru_cache
def rnd(a,b):return (2*a+b)//(2*b)
def centre(p,j,h,r=4):return rnd(r<<(p+2*j),((1<<(j+1))+2*h+1)**2)
@lru_cache(None)
def tables(p,n,J,L,r=4):
    # J exact transitions, then use top a bits of the prefix for the first difference.
    tab=[]
    for j in range(n-1):
        m=p-j
        if j<J:
            a=j+1
            q=[centre(p,j+1,i,r)-centre(p,j,i>>1,r) for i in range(1<<a)]
            sym=False
        else:
            a=min(j,max(0,L-j))
            q=[rnd(r<<(p-j-3+3*(a+1)),((1<<(a+1))+2*i+1)**3) for i in range(1<<a)]
            sym=True
        tab.append((a,sym,np.array(q,I)))
    return tab
def arithmetic(x,param,verify_wrap=True):
    p,n,J,L,r=param
    k,N0=scale(x)
    w=centre(p,0,0,r)-((N0*r)<<(p-24))
    h=np.zeros_like(x)
    wraps=0
    for j,(a,sym,ds) in enumerate(tables(*param)):
        b=(w>=0).astype(I)
        if sym: u=ds[h>>(j-a)]*(1-2*b)
        h=2*h+b
        if not sym: u=ds[h]
        w+=u
        if verify_wrap:
            lim=1<<(p-j-1)
            if w.min() < -lim or w.max()>=lim:
                wraps+=int(((w< -lim)|(w>=lim)).sum())
                w=(w+lim)%(2*lim)-lim
    h=2*h+(w>=0)
    th=((((1<<n)+h)*2+1)<<(64-11-n-1+k)).astype(U)
    return th,wraps
def scan(params,name):
    rec={str(s):dict(wraps=0,rows=sum(len(t[2]) for t in tables(*s))) for s in params}
    for x in chunks():
        ref=reference(x)
        for t in params:
            phase,wraps=arithmetic(x,t)
            d=rec[str(t)]
            check(d,x,phase,ref)
            d['wraps']+=wraps
    for t,d in rec.items():print(t,d,flush=True)
    save(name,dict(variants=rec),['common.py','digits.py'])
if __name__=='__main__':
    scan([(p,n,J,L,r) for p in (27,28,29) for n in (24,25) for J,L in ((12,27),(12,26),(13,28)) for r in (3,4)],'scan')


