# SPDX-License-Identifier: Apache-2.0
from absorb import *
CASES={
    'C1':(24,16,12,False,'low'),
    'C2':(24,16,10,False,'low'),
    'C3':(24,12,12,False,'low'),
    'C4':(15,16,12,False,'low'),
    'C5a':(15,16,12,True,'natural'),
    'C5b':(15,12,12,True,'natural'),
    'C6a':(24,16,12,True,'natural'),
    'C6b':(24,16,10,True,'natural'),
    'N1':(24,16,12,False,'natural'),
    'N4':(15,16,12,False,'natural'),
}
def run(p,args):
    for key in (CASES if args==['full'] else args):
        r,rank,l,pair,order=CASES[key]
        guard(t)
        for k in range(8 if pair else 14):
            name=key+'_k'+str(k)
            if (ROOT/'waves'/f'{name}.npz').exists():
                state,row=load(name)
            else:
                if not k:
                    if pair:
                        state=source(p,r,order)
                        x,e,w,o,L,spec=state
                        v=decode(x[N:],e).reshape(*w.shape[:2],N)
                        m,H=co.summary(p.chem,tensor(v,w),w,o)
                        persist(name,state,dict(e_c=p.error(gpu(v),gpu(w)),e1_partial=1000*np.linalg.norm(co.matched(H,decode(x[:N],e))[0]),**m))
                    else:
                        state,row=load('deep%d_%s'%(r,order))
                        row['shared_anchor']='deep%d_%s'%(r,order)
                        persist(name,state,row)
                else:
                    wave(p,name,state,16-2*k if pair else k,(rank,l,pair))
                state,row=load(name)
            if row['e_c']>21.0:
                log('stop',name=name,e_c=row['e_c'])
                break
        flush()

