"""Adaptive quotient grid for the 7-bit centered-root control."""
from pathlib import Path
import sys,math,json,hashlib,os
import numpy as np
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
A=ROOT.parent
Z=A/'chair/fusion36'
sys.path[:0]=[str(Z),str(A/'new_linear'),str(A/'direct')]
from exception import adjust_pre_div2,offset
from numeric import reference,main
from router import observable
from rank import rank
from screen import wrap,N
from fit import fit
import angles,idle
B=1<<26
def save(p,doc):
    (ROOT/p).write_text(json.dumps(doc,indent=2)+'\n')
def read(p):return json.loads(Path(p).read_bytes())
def batches(last=N):
    for start in range(0,last,65536):
        yield np.arange(start+1,min(last,start+65536)+1,dtype=np.int64)
def initial(x):
    k,q,_,D,_=adjust_pre_div2(x)
    return k,q,D
def boundary(p,d,f=1,mode='pole',bias=0):
    # Compare D+1/2 with d*2^17*p/(2^26+p). A half unit
    # is represented exactly for f>=1. Never form (d<<17)*p.
    scale=1<<(9-f)
    base=p*d
    if mode=='pole':
        div=scale*(B+p)
        return (base*B+div//2+bias*(div//16))//div
    if mode=='linear':return (base+scale//2)//scale
    if mode=='second':return (base*(B-p)+scale*B//2)//(scale*B)
    if mode=='third':
        # The omitted fourth and later terms have a tiny effect in
        # input units. Avoid overflowing int64 on the product p^3*d.
        return (base*(B-p)+((base*p + (1<<12))>>13)*p//(1<<13)+scale*B//2)//(scale*B)
    raise ValueError(mode)

def grid(D,d,f=1,mode='pole',bias=0,trace=False):
    p=np.zeros_like(D);t=np.zeros_like(D)
    r=(D<<f)+((1<<(f-1)) if f else 0)
    steps=[]
    bad=np.zeros_like(D)
    for j in range(17,-1,-1):
        a=np.where(r>=0,1,-1)
        pn=p+(a<<j)
        tn=boundary(pn,d,f,mode,bias)
        dx=tn-t
        rn=r-dx
        width=1+j+f
        # The residual is about d*2^(j-9+f); the narrowing width
        # is checked rather than presumed.
        if trace:steps.append((a,pn,dx,rn,tn))
        bad|=(rn!=wrap(rn,width)).astype(np.int64)<<j
        r,p,t=rn,pn,tn
    out=p-(r<0)
    if trace:return out,r,bad,steps
    return out,r,bad

def test(cases,limit=65536):
    x=np.arange(1,limit+1,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,q,D=initial(x)
    d=q*2+1
    target,tol=reference(x)
    for kw in cases:
        p,r,bad=grid(D,d,**kw)
        u=2*p+1
        y,rr=main(q,u)
        w=observable(y,k)
        err=((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        print(kw,int(bad.astype(bool).sum()),'range',u.min(),u.max(),'fails',np.sum(np.abs(err)>tol), 'worst',x[np.argmax(np.abs(err)-tol)], 'high',np.flatnonzero(np.abs(err[:255])>tol[:255])[:10]+1)
if __name__=='__main__':test([dict(f=f,mode=mode) for f in (1,2,3,4)for mode in ('pole','second','third')])
