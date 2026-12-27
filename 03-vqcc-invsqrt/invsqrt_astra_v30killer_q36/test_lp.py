# SPDX-License-Identifier: Apache-2.0
from survey import *
from screen import arr,lib
from router import observable
from numeric import frontend,main
from vendor import imodel as M
def alt(t,sel):
    x=np.arange(1,256,dtype=np.int64)
    k,n,q,dr=M.norm_root(x)
    sig,_=M.div1(q,dr)
    D=M.div2_dividend(sig,k*0)
    if sel=="early":D^=((k==8)|(k==9)).astype(int)
    z,_=M.div2(q,D)
    p=M.quotient(z)[1]
    if sel=="post":p^=np.array([0,1,3,2])[k-7]
    t.raw=p
def prep(t,h,sel='post',pad=0):
    alt(t,sel)
    t.prepare(h,(0,0,0,0),4)
    if t.wrap:return False
    if sel=='early':
        k=t.k[:255].astype(np.int64)
        p=t.p[:255].astype(np.int64)
        u=2*p+h[(p>>7)+2048]
        y,_=main(t.q[:255].astype(np.int64),u^((k==9)|(k==10)).astype(int))
        t.w[:255]=y<<k
    end=1<<20
    k=t.k[:end].astype(np.int64)
    w=t.w[:end]
    w[:]=observable(w>>k,k)
    t.error=((t.w.astype(np.uint64)<<28)-t.tar).view(np.int64)
    return True
if __name__=='__main__':
    t=Chart('root')
    for s,h,o in [(13,4,-4),(13,4,-5),(14,5,-2),(12,4,-8),(12,5,-8),(12,4,-7),(12,4,-6),(13,5,-4),(13,5,-5),(14,4,-2)]:
        T,z,p,w,l,f,cb=pieces(h)
        H=exact(h,o,s) if s!=12 else (w-339+((5+2*(cb+o))>>2))*2+(T&1)
        for sel in ['post','early']:
            if not prep(t,H,sel): continue
            sol=t.fit()
            print(s,h,o,sel,brief(sol),flush=True)
            if sol.get('margin',-1)>0:
                (ROOT/'tmp'/f'fit{s}_{h}_{o}_{sel}.json').write_text(json.dumps(sol,indent=2))
                print('32',brief(t.fit(1)),flush=True)

