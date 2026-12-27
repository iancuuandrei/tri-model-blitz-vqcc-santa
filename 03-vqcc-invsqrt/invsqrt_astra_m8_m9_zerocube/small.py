# SPDX-License-Identifier: Apache-2.0
"""Cheap integer prefilter. Fit only passing arithmetic profiles on the full domain."""
from sweep import *
from front import words
from router import observable
from model import main
codes=[[0,*p] for p in itertools.permutations([1,2,3])]
def shortlist(m,cr,f1,f2,deg=2,n=8192):
    target,tol=reference()
    x=np.arange(1,n+1,dtype=np.int64)
    s=[m,cr,f1,f2,4,0,0]
    k,q,p=words(x,s);d=2*q+1
    items=[]
    for L,g in [(x,g) for x in range(min(m+2,11),min(m+2,11)-4,-1) for g in [0,1]]:
        t,h,bias,km,y=series(m,cr,L,g,deg)
        for off in range(-5*(1<<g),5*(1<<g)):
            H=(h+bias+off)>>g
            H^=(H^t)&1
            if H.min()<-7:continue
            pp=np.broadcast_to(p,(6,n)).copy()
            pp[:,:255]^=np.array(codes,dtype=np.int64)[:,k[:255]-7]
            u=2*pp+H[(pp>>(L-1))+(len(t)//2)]
            good=(u.max(axis=1)<1<<(26-m))&(u.min(axis=1)>=-(1<<(26-m)))
            if not np.any(good):continue
            for mode in [0,4]:
                y,r=main(d,m,u,mode=mode)
                w=observable(y,k[None,:])
                e=((w.astype(np.uint64)<<28)-target[:n]).view(i64)
                # approximate worst ratio after free intercept and rescaling
                er=e/tol[:n]
                for i in np.flatnonzero(good&(y.max(axis=1)<1<<26)&(y.min(axis=1)>=1<<25)):
                    a=er[i]
                    key=max(abs(a.min()),abs(a.max()))+.25*(a.max()-a.min())
                    items.append((round(float(key),5),L,g,off,mode,codes[i],int(H.min()),int(H.max())))
    return items
def candidates(m,cr,f1,f2,deg):
    items=shortlist(m,cr,f1,f2,deg,1024)
    name=('cr' if cr else 'dd')+str(m)
    print(name,len(items),flush=True)
    by={}
    for item in sorted(items):
        key=item[1],item[2]
        if key not in by:by[key]=item
    print(sorted(by.values()),flush=True)
    Path('tmp/'+name+f'_{f1}{f2}_{deg}_small.json').write_text(json.dumps(sorted(items)))
if __name__=='__main__':
    for m in [8,9,10]:
        for cr in [0,1]:
            candidates(m,cr,5+cr,2,2)
