# SPDX-License-Identifier: Apache-2.0
"""Evaluate parking at two distinct cuts. Use the actual carry decisions for every input."""
from explore import *
from prefix import compact,solve
from scale import cols
def small(dc,uc,start=1,H=None):
    x=np.arange(start,256,dtype=np.int64)
    k,n,q,dr=M.norm_root(x)
    kt=k.copy()
    s,r=M.div1(q,dr)
    D=M.div2_dividend(s,k*0)^np.array(dc)[k-7]
    z,V=M.div2(q,D)
    _,p=M.quotient(z)
    h=correction() if H is None else H
    u=2*p+h[(p>>7)+2048]
    enc=u^np.array(uc)[k-7]
    y,r=main(q,enc)
    w=observable(y,kt)
    return k,q,D,p,u,enc,y,r,w
def scan():
    t=init()
    for b in (-3,-4,-5):
        h=spec(8,13,4,b,0)
        setword(t,h=h)
        for perm in itertools.permutations([1,2,3]):
            dc=[0]+[z&1 for z in perm];uc=[0]+[z>>1 for z in perm]
            k,q,D,p,u,e,y,r,w=small(dc,uc,H=h)
            if np.any((u^p)<0) or np.any(abs(u)>=524288):
                print('wrap',b,dc,uc,flush=True)
                continue
            t.w[:255]=w
            t.error[:255]=((w.astype(np.uint64)<<28)-t.tar[:255]).view(np.int64)
            f,ix=t.lp(seed=np.array(WITNESS)-1,stop=False)
            g,_=t.lp(mask=0,seed=ix,stop=False)
            print(b,dc,uc,'start',1,'free',f['margin'],'fixed',g['margin'],'worst',g['worst_x'],flush=True)
def doubleD():
    t=init()
    for b in (-3,-4,-5,-6):
        h=spec(8,13,4,b,0)
        setword(t,h=h)
        for perm in itertools.permutations((1,2,3)):
            dc=(0,)+perm
            k,q,D,p,u,e,y,r,w=small(dc,[0]*4,H=h)
            if np.any((u^p)<0) or np.any(abs(u)>=524288):
                print(b,dc,'wrap');continue
            t.w[:255]=w
            t.error[:255]=((w.astype(np.uint64)<<28)-t.tar[:255]).view(np.int64)
            f,ix=t.lp(seed=np.array(WITNESS)-1,stop=False)
            g,_=t.lp(mask=0,seed=ix,stop=False)
            print(b,dc,f['margin'],g['margin'],g['worst_x'],flush=True)
if __name__=='__main__':
    import sys
    if '--double-D' in sys.argv:doubleD()
    else:scan()
