"""First screen. Integer arithmetic for the two odd divisors and terminal quotient."""
from pathlib import Path
import math, os, sys, json
from math import isqrt
import numpy as np
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'): assert os.environ.get(key,'1')=='1',key
ROOT=Path(__file__).resolve().parent
C=ROOT.parent/'chair'/'fusion36'
sys.path.insert(0,str(C))
import core
from router import observable
from numeric import main, reference
N=3133452
def inputx(x,small=(4194301,1527887,1600561)):
    k=(21-(np.frexp(x)[1].astype(np.int64)-1))>>1
    n=x<<(2*k)
    for i,smalln in enumerate(small):
        k[x==i+1]=8
        n[x==i+1]=smalln
    q=np.sqrt(n).astype(np.int64)>>3
    d=2*q+1
    return k,n,q,d,n-16*d*d
def wrap(r,w):
    return ((r+(1<<(w-1)))&((1<<w)-1))-(1<<(w-1))
def tapered(delta,d,top,last,f,mode='round'):
    r=delta<<f
    bits=top+10+f
    out=-(r<0).astype(np.int64)
    for i in range(top,-last-1,-1):
        s=(r<0).astype(np.int64)
        j=-(i+f)
        if j<=0: v=d<<(-j)
        else:
            a=(d>>(j-1))&1
            if j==1:
                if mode.startswith('bias'): a=1-s
                if mode.startswith('up'): a=s
                ref=s
            elif mode.endswith('mux') and j>2: a=np.where(s==ref,(d>>(j-2))&1,a)
            elif mode.endswith('alt') and j>2: a=np.where(s,(d>>(j-2))&1,a)
            v=(d>>j)+a
        r=wrap(r+(2*s-1)*v,i+10+f)
        out=2*out+(r>=0)
    return out,r
def second(D,d,more=False):
    if more: return tapered(D,d,8,9,3,'round')[0]
    # The control's virtual input digit joins at shift -3.
    r=D*2
    p=-(r<0).astype(np.int64)
    for i in range(8,-10,-1):
        s=(r<0).astype(np.int64)
        if i>=0: v=d<<(i+1)
        elif i==-1: v=2*((d>>1)+s)
        elif i==-2:
            v=2*((d>>2)+((d>>1)&1))
            old=s
        else:
            j=-(i+1)
            if i==-3: r=r+(old^((d>>1)&1))
            v=(d>>j)+np.where(s,(d>>(j-1))&1,(d>>(j-2))&1)
        r=wrap(r+(2*s-1)*v,i+11)
        p=2*p+(r>=0)
    return p
def ideal(p,k3=1.25):
    a=p.astype(float)/2**25
    return np.rint(2*p+p*a*(1.5+a*k3)).astype(np.int64)
def stats():
    variants=['exact','wrong','d12','t5','t5mux','t6','t6mux','t7','t7mux','t6plus','t7plus']
    st={a:dict(max_abs_U=0.,outside_8=0,max_ratio=0.,bad=0,worst=0,viol_abs=0.) for a in variants}
    over=0;ext=[0,0];ex=[]; c12=[0,0]
    for i in range(0,N,65536):
        x=np.arange(i+1,min(N,i+65536)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        h=2**27*(4*d/np.sqrt(n)-1)
        t=-g*2.0**21/d**2
        D0=-(g*4096//d)-1
        ov=D0<-(1<<17)
        if ov.any() and len(ex)<4: ex += x[ov][:4].tolist()
        over+=int(sum(ov));ext=[min(ext[0],int(D0.min())),max(ext[1],int(D0.max()))]
        code=np.maximum(0,k-7)
        for tag in variants:
            if tag in ('exact','wrong'): u=ideal(t,1.25 if tag=='exact' else 2.5)
            else:
                if tag=='d12': D=D0
                else: D=~tapered(g,d,5,12,int(tag[1]),'round' if 'mux' not in tag else 'mux')[0]
                p=second(D^code,d,'plus' in tag)
                u=ideal((p+.5) if 'plus' not in tag else (p+.5+256/d))
            y,v=main(q,u)
            err=np.abs(y-2**36/np.sqrt(n))
            tol=2**12/np.sqrt(n)
            m=x>=4
            z=st[tag]; b=int(np.argmax(np.where(m,err/tol,-1)))
            if err[b]/tol[b]>z['max_ratio']: z.update(max_ratio=float(err[b]/tol[b]),worst=int(x[b]))
            z['bad']+=int(np.sum((err>tol)&m));z['outside_8']+=int(np.sum((np.abs(u-h)>8)&m))
            z['max_abs_U']=max(z['max_abs_U'],float(np.abs(u-h)[m].max()))
            z['viol_abs']=max(z['viol_abs'],float((err-tol)[m].max()))
    return dict(rows=N-3,D_range=ext,overflows_including_small=over,first=ex,controls=st)
if __name__=='__main__':
    s=stats()
    print(json.dumps(s,indent=2));(ROOT/'first.json').write_text(json.dumps(s,indent=2)+'\n')
