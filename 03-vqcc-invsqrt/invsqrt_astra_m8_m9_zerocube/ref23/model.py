# SPDX-License-Identifier: Apache-2.0
"""Integer recurrence oracle. A signed digit is negative iff the pre-row remainder is negative."""
import numpy as np
from pathlib import Path
import math, json, itertools
from functools import lru_cache
from fractions import Fraction
ROOT=Path(__file__).resolve().parent
N=3133452
def ref(x):
    rs=[math.isqrt((1<<130)//int(i)) for i in x]
    return np.array([((i+1)>>1)%2**64 for i in rs],np.uint64),np.array([i>>25 for i in rs],np.int64)

def norm(x,m):
    k=(21-np.floor(np.log2(x)).astype(np.int64))//2
    n=x<<(k*2)
    assert ((n>=2**20)&(n<2**22)).all()
    q=np.sqrt(n>>(20-2*m)).astype(np.int64)
    assert ((q*q<=(n>>(20-2*m)))&((q+1)**2>(n>>(20-2*m)))).all()
    d=q*2+1
    r=n-(d*d<<(18-2*m))
    return k,n,d,r

def extrema(x,m):
    k,n,d,r=norm(x,m)
    a=1<<(18-2*m)
    stats={}
    for name,c in [('delta_by_16d2',16),('eps',a)]:
        f=r/(d*d*c)
        vals=[]
        for i in [f.argmin(),f.argmax(),np.abs(f).argmax()]:
            t=Fraction(int(r[i]),int(d[i]**2*c))
            vals.append(dict(x=int(x[i]),n=int(n[i]),d=int(d[i]),delta=int(r[i]),ratio=str(t),value=float(t)))
        stats[name]=dict(zip(['min','max','extreme'],vals))
    for name,h in [('DD',Fraction(stats['eps']['extreme']['ratio'])),('CR',Fraction(1,2**(m+1)+1))]:
        for i in (2,3,4,5):
            z=abs(h)**i*(Fraction(math.comb(2*i,i),4**i) if name=='DD' else 1)
            stats[name+str(i)]=dict(power=str(abs(h)**i),term=str(z),absolute=float(z),tol_multiples=float(z*2**24))
    stats['delta_range']=[int(r.min()),int(r.max())]
    stats['root_range']=[int(d.min()//2),int(d.max()//2)]
    return stats

def wrap(r,bits):
    return ((r+(1<<(bits-1)))&((1<<bits)-1))-(1<<(bits-1))

def div(d,m,r,top,cut,nrows,add=0,mode=0):
    r=(r<<cut)+add
    y=-(r<0).astype(np.int64)
    for t in range(top,top-nrows,-1):
        j=-cut-t
        s=(r<0).astype(np.int64)
        if j<=0: a=d<<-j
        else:
            c=d>>(j-1)&1
            if mode and j==1:c=s
            elif mode and j==2:ref=s;c=1-s
            elif mode and 3<=j<=m+int(mode==2):c=np.where(s==ref,d>>(j-2)&1,c)
            a=(d>>j)+c
        r=wrap(r-(1-2*s)*a,m+3-j)
        y=y*2+(r>=0)
    return y,r

def root_cont(d,m,r,f,rows):
    # Successive root updates. Trial interval half-width a=2^(9-m).
    w=9-m
    u=r<<f
    t=d<<w
    y=-(u<0).astype(np.int64)
    for j in range(1,rows+1):
        s=(u<0).astype(np.int64)
        h=w-j
        # t is centre before the update in units 2^(h+1)
        if j==1:t=d
        # signed update by (4*t +- 1) * 2^(2h)
        z=4*t+1-2*s
        e=f+2*h
        a=z<<e if e>=0 else (z+(1<<(-e-1)))>>-e
        u=wrap(u-(1-2*s)*a,22-m+f-j)
        y=y*2+(u>=0)
        t=2*t+1-2*s
    return y,u

def front(x,m,kind='DD',f=5,mode=0,mode2=0,cut2=1):
    k,n,d,r=norm(x,m)
    bp=22-m+f
    top=19-2*m
    if kind=='DD':
        a,r1=div(d,m,r,top,f,bp-1,mode=mode)
    else:
        # g = (sqrt(n)-centre) / centre. P represents -2^(22+f)*g.
        # With 22-m+f-1 root digits, scale A by 2 at DIV2.
        a,r1=root_cont(d,m,r,f,bp-2)
    # A has bp bits (DD) or bp-1 (CR), second divider is one bit wider than A in CR.
    b,r2=div(d,m,~a,bp-m-4,cut2,bp-1,1<<(cut2-1),mode2)
    return k,d,b,r1,r2

def main(d,m,U,a=27,mode=0):
    e=27+m-a
    R=(1<<a)+U
    h=R//(2*d)
    R-=(2*h+1)*d
    y=h*2+(R>=0)
    for j in range(1,e+1):
        s=(R<0).astype(np.int64)
        c=d>>(j-1)&1
        if mode and j==1:c=s
        elif mode and j==2:ref=s;c=1-s
        elif mode and 3<=j<=mode:c=np.where(s==ref,d>>(j-2)&1,c)
        R=wrap(R-(1-2*s)*((d>>j)+c),m+3-j)
        y=y*2+(R>=0)
    return y,R

def ideal(P,kind,a,f,L=0,degree=5,off=0,par=0):
    h=a-22-f
    B=(P<<h)
    t=((B>>L)+.5)*2.**L if L else B+(2.**(h-1))
    v=t/(2.**a)
    terms=[(math.comb(2*i,i)/2.**i if kind=='DD' else 1.)*v**i for i in range(2,degree+1)]
    H=np.rint(sum(terms)*2.**a+2.**(h-1)+off).astype(np.int64)
    if par:H^=(H^(B>>L)^(par-1))&1
    return B+H

def basis(y,k):
    w=y<<k
    v=w|(w>>26)
    return v,((w+((w>>26)&~127)).astype(np.uint64)<<28)

if __name__=='__main__':
    x=np.arange(1,N+1,dtype=np.int64)
    stats={m:extrema(x,m) for m in [6,5]}
    print(stats,flush=True)
    (ROOT/'analysis/residuals.json').write_text(json.dumps(stats,indent=2))
    t,l=ref(x)
    np.savez('tmp/ref.npz',target=t,tol=l)
    for m in (6,5):
        for kind in ('DD','CR'):
            for f in (5,4):
                k,d,P,r1,r2=front(x,m,kind,f)
                np.savez(f'tmp/{kind}{m}{f}.npz',k=k,d=d,P=P)
                w=(1<<(22+f))*(2.**(9-m)*d/np.sqrt(x<<(k*2))-1)
                U=ideal(P,kind,27,f)
                print(kind,m,f,'P',P.min(),P.max(),'res',r1.min(),r1.max(),r2.min(),r2.max(),'ideal error (N)',(U-w*2**(5-f)).min(),(U-w*2**(5-f)).max(),flush=True)
                y,R=main(d,m,U,27)
                v,e=basis(y,k)
                res=(e-t).view(np.int64)/(1<<28)
                print('raw y',y.min(),y.max(),res.min(),res.max(),np.abs(res/(l*2.**-28)).max(),flush=True)
