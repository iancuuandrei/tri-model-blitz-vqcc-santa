"""One displacement of the dividend, before the final ordinary digits."""
from pathlib import Path
import sys,math,json,os,ctypes,subprocess
import numpy as np
from functools import lru_cache
ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/'direct'
sys.path.insert(0,str(BASE))
from design import inputx,second,observable,offset,main,reference,ft,N,wrap

def finish(x,D,strict=True):
    k,n,q,d,g=inputx(x)
    p=second(D,d)
    u=(2*p+1)^np.array([0,1,3],dtype=np.int64)[np.maximum(0,k-7)]
    y,r=main(q,u)
    code=(r^(y>>7)^(y>>6)^(q>>5)^(q>>1)^(((y>>6)^(y>>5))&(q^(q>>1))))&1
    if strict:
        assert np.array_equal(code,u&1) and np.array_equal(code,k<8)
        assert np.all((u>=-(1<<19))&(u<1<<19)&(y>=1<<25)&(y<1<<26))
    return observable(y,k)

def correction(P,d,bits=0,qbits=8,fn=0):
    # P = t * 32768, f=6. Desired correction in units of Delta/64.
    # 192*t^2 - 80*t^3/d = 3*P^2/2^24 - 5*P^3/(d*2^41).
    p=np.abs(P)
    if bits:
        cut=17-bits
        p=(np.minimum(p>>cut,(1<<bits)-1)*2+1)<<(cut-1)
    dd=d if qbits==8 else ((d>>(8-qbits))*2+1)<<(7-qbits)
    if fn==0:
        # Exact division here is a precision reference only.
        return (3*P*P*(dd<<17) - 5*np.sign(P)*p**3+(dd<<40))//(dd<<41)
    if fn>=3:
        e=fn-2
        cube=((5*p**3<<e)+(dd<<40))//(dd<<41)
        return (3*P*P+(1<<23)-np.sign(P)*(cube<<(24-e)))>>24
    sq=(3*P*P+(1<<23))>>24
    cube=np.sign(P)*((5*p**3+(dd<<40))//(dd<<41))
    return sq-(cube if fn==1 else 0)

def rec(g,d,l=11,bits=0,qbits=8,fn=0,f=6,trace=False):
    # h = 2^(18-l). A center of the initial linear quotient cell is an
    # odd multiple of h. Signed digits are positive at equality.
    h=1<<(18-l)
    r=g<<6
    P=np.zeros_like(g)
    pre=[]
    for j in range(17,17-l,-1):
        a=np.where(r>=0,1,-1)
        P+=a<<j
        r-=a*(d<<(j-6))
        if trace:pre.append(r.copy())
    K=correction(P,d,bits,qbits,fn)
    move=512-h
    anchor=P-move
    residual=r+(move>>6)*d-K
    if f<6:residual=(residual+(1<<(5-f)))>>(6-f)
    S=anchor.copy()
    r=residual.copy()
    post=[]
    for j in range(8,-1,-1):
        a=np.where(r>=0,1,-1)
        S+=a<<j
        z=12-f-j
        v=d<<(-z) if z<=0 else (d+(1<<(z-1)))>>z
        r-=a*v
        if trace:post.append(r.copy())
    D=-S-(r>=0)
    if trace:return D,P,K,anchor,residual,r,pre,post
    return D

@lru_cache(None)
def refs():
    # The cache is a read-only acceleration. Validation redoes the integer roots.
    cache=BASE/'reference.npy'
    if cache.exists():
        a=np.load(cache,mmap_mode='r')
        return a[0].view(np.uint64),a[1]
    t=np.empty(N,np.uint64);tm=np.empty(N,np.int64)
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        tg,to=reference(x)
        t[i:i+len(x)]=tg-(offset(x).astype(np.uint64)<<61)
        tm[i:i+len(x)]=to
    return t,tm

def fit(w):
    t,tm=refs()
    z=((w.astype(np.uint64)<<28)-t).view(np.int64)
    return ft.fit(w,z,tm)

