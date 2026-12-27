# SPDX-License-Identifier: Apache-2.0
"""Integer model for the two 18-step tapered odd divisions and a four-lane endpoint."""
from pathlib import Path
import math, json, os
import numpy as np
from numeric import reference, main
from vendor import imodel as M

BASE=Path(__file__).resolve().parent
M.SPECIAL={}
def quotient(d, initial, top, cut, rule='neon', mid=0):
    x=initial.astype(np.int64)<<cut
    if top==8: x+=mid
    a=-(x<0).astype(np.int64)
    for t in range(top,top-18,-1):
        s=(x<0).astype(np.int64)
        j=-(t+cut)
        if j<=0:
            op=d<<(-j)
        else:
            lo=d>>(j-1)&1
            prev=d>>max(0,j-2)&1
            if j==2: ref=s
            if rule=='round': c=lo
            elif j==1: c=s
            elif rule=='neon': c=np.where(s,lo,prev)
            elif rule=='ref': c=1-s if j==2 else np.where(s==ref,prev,lo) if j<=7 else lo
            else: raise ValueError(rule)
            op=(d>>j)+c
        x=M._wrap(x-(1-2*s)*op,10-j)
        a=a*2+(x>=0)
    return a,x

def front(x,rule='neon',mid=0):
    k,n,q,r=M.norm_root(x)
    d=q*2+1
    a,low=quotient(d,r,5,5,rule)
    D=(~a)^((k==8)|(k==9))
    p,low2=quotient(d,D,8,1,rule,mid)
    return k,q,D,p

def fold(p,q,k):
    select=1^((p>>1)^(p>>6)^(p>>8)^(q>>1)^(q>>2)^(q>>6))&1
    return p ^ ((k>=9).astype(np.int64)*(3^(q>>1&1)^(select*12)))

def getref():
    cache=BASE/'tmp'/'reference.npz'
    if not cache.is_file():
        cache.parent.mkdir(exist_ok=True)
        a,b=reference(range(1,3133453))
        np.savez(cache,a=a,b=b)
    with np.load(cache) as f:return f['a'],f['b']

def lane_word(k,y):
    # Bits 1..32 in descending groups of four, six cyclic quartets.
    # Sign word complement. For 0<=k<=10 retain a copy in unused slots.
    val=y<<k
    for lane in range(4):
        p=(lane+k)>>2
        digit=24-((lane+k)&3)
        for group in range(6):
            pos=24-lane-4*group
            idx=digit-4*(group+p)
            if pos<=0:continue
            if lane<2:
                ri=np.where(group+p<6,idx,np.where((group+p==6)&(((lane+k)&3)==0),0,digit-20))
            else:
                ri=np.where(group+p<6,idx,np.where((group+p==6)&(((lane+k)&3)==0),0,digit-20))
            val|=((y>>ri)&1)<<(pos) & (((1<<k)-1))
    return val

def charge(margin,n):
    if margin<=0:return None
    return n*(.56*math.log2(n*(1<<64)/(math.pi*margin))+5.3)/4

def calibrate(k,y,ref,n=32,kind='zero',free=False,stop=False):
    from lp import fit
    target,tol=ref
    w=y<<k
    if kind=='repeat': w|=(w>>26)
    elif kind=='ideal':
        w|= (1<<k)-1
    elif kind=='lane': w=lane_word(k,y)
    elif kind!='zero':raise ValueError(kind)
    drop=33-n
    w=w&~((1<<drop)-1)
    er=((w.astype(np.uint64)<<28)-target).view(np.int64)
    masks=np.array([(w>>j)&1 for j in range(drop,33)],dtype=np.int8)
    if free: masks=np.vstack((masks,np.ones_like(masks[0])))
    res,idx=fit(masks,er,tol,stop_if_infeasible=stop)
    if not res['rejected']:
        res['charge']=charge(res['margin'],n)
        res['angles']=[(1<<(28+j))+v for j,v in enumerate(([0]*drop)+res['delta'][:n])]
        if drop:res['angles'][0]=0
    return res

def ideal(p):
    t=-p.astype(np.float64)/(1<<25)
    return np.floor((1<<27)*(.375*t*t-.3125*t**3+35/128*t**4)+.5).astype(np.int64)

if __name__=='__main__':
    from affine import from_config
    ref=getref()
    x=np.arange(1,3133453,dtype=np.int64)
    recs=[]
    for rule,mid in [('neon',0),('ref',1),('round',0),('round',1)]:
        k,q,D,p=front(x,rule,mid)
        np.savez(BASE/'tmp'/f'{rule}{mid}.npz',k=k,q=q,p=p)
        for desc,c in [('ideal',ideal(p)-1),('packed',from_config(('511',1,14,6,0,6178))[1][(p>>7)+2048])]:
            u=2*p+c
            wr=int(np.count_nonzero((u<-524288)|(u>524287)))
            print(rule,mid,desc,'wrap',wr,flush=True)
            if wr:continue
            y,r=main(q,u^(k>=9))
            for n,fr in [(32,True),(32,False),(33,False)]:
                res=calibrate(k,y,ref,n,'zero',fr)
                print(rule,mid,desc,n,fr,res['margin'],res['charge'],flush=True)
                recs.append(dict(rule=rule,mid=mid,desc=desc,n=n,free=fr,**res))
                (BASE/'analysis'/'screen.json').write_text(json.dumps(recs,indent=2))

def phase_word(y,k):
    """The live bits come from y. The three following bits use the
    low digit XOR the high residue bit. Lower slots contain one."""
    w=y<<k
    for j in range(1,10):
        off=k-j
        b=np.where(off>=4,1,(y&1)^((off>>1)&1))
        w|=(b&(off>0))<<j
    return w
