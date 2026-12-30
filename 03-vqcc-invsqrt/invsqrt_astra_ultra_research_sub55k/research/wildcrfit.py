# SPDX-License-Identifier: Apache-2.0
"""Jointly fit the phase to the *actual* propagated word errors. One certified
dual and one direct all-domain pass through integer uint64 labels for each."""
from wildcr import *
from angle_lp import full_fit,worst_rows,subset_sum
def dot(x,m,pre,config):
    cut,t,deg,f,bias=config
    k,d,P=div2(x,m,'exact',pre)
    h=correction(P,m,cut,t,deg,f,bias<<(23-cut))
    y=main(k,d,P,h,m,'down')
    w=((y<<k)+1)>>1
    return w.astype(U)
def run(m,options):
    n=len(options);w=np.empty((n,N),np.uint64)
    for x in chunks(65536):
        geo=get_front(x)
        for i,k in enumerate(options):w[i,x-1]=dot(x,m,geo,k)
    out=[]
    for v,opt in zip(w,options):
        e=((v<<29)-refs()[:,0]).view(I);tol=refs()[:,1].view(I)
        start=np.unique(np.r_[np.arange(50),worst_rows(tol-e,160),worst_rows(tol+e,160)])
        a=full_fit(v,e,tol,32,start)
        c=Check()
        for x in chunks(65536):
            r=v[x-1];y=(r<<29)+subset_sum(r,a['mods']).astype(U)
            c.update(x,y)
        d=c.result(32,1)
        assert a['min_margin']==c.m and a['failures']==c.bad
        print(m,opt,int((tol<np.abs(e)).sum()),d['min_margin'],d['failures'],d['rotation_eq'],flush=True)
        out.append(dict(config=opt,lp=a,check=d,raw_failures=int((tol<np.abs(e)).sum()),nominal_min_margin=int(np.min(tol-np.abs(e)))))
        del e,start
    write(f'wildcrfit{m}',dict(m=m,rounding='down',trials=out))
if __name__=='__main__':
    m=int(sys.argv[1])
    run(m,[(23,6,3,1,12),(22,6,3,2,12),(22,7,3,2,12),(21,6,3,2,12),(22,7,3,2,13)] if m==6 else [(20,9,4,3,12),(21,9,4,2,12),(21,8,4,2,12),(22,9,4,2,12)])
