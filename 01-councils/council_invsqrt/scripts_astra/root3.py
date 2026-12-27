"""Independent finite-integer experiments for the council. No circuit files."""
from math import isqrt, pi, log2
import numpy as np
from collections import Counter
import os,sys,json
from pathlib import Path
N=3133452
BS=32768
MASK=(1<<64)-1
def chunks(start=1,stop=N+1):
    for i in range(start,stop,BS): yield np.arange(i,min(i+BS,stop),dtype=np.int64)
def ref(x):
    rs=[isqrt((1<<130)//v) for v in x.tolist()]
    return np.array([((i+1)>>1)&MASK for i in rs],np.uint64),np.array([i>>25 for i in rs],np.int64)
def price(r,z,b=0): return (b+r*(5.3+.56*log2(r*(1<<64)/(pi*z))))/4 if z>0 else None
def sg(x,w): return ((x+(1<<(w-1)))&((1<<w)-1))-(1<<(w-1))
def norm(x,m,split=None):
    k=(21-np.floor(np.log2(x)).astype(np.int64))//2
    n=x<<(2*k)
    assert np.all((n>=2**20)&(n<2**22))
    h=9-m
    q=np.sqrt(n>>(2*h+2)).astype(np.int64)
    assert np.all((q*q<<(2*h+2)<=n)&(n<((q+1)**2<<(2*h+2))))
    d=q*2+1
    if split is not None:
        # snap lower range to the finer grid, upper range has even d
        d=np.where(q<split,d,4*(q>>1)+2)
    a=d<<h
    return k,d,a,n-a*a
def cr(d,a,delta,m=6,c=3,F=14,f=5,e=2,rule=0,counts=None,g=1):
    """Continue sqrt(a*a+c*delta), signed Z=floor((sqrt-a)*2^F).
    First w=2^(h+e-1). Each sign leaves a physical top wire."""
    h=9-m
    l=h+e+F
    rem=c*(delta<<f)
    b0=22-m+f+e+g
    assert np.all(sg(rem,b0)==rem)
    ctr=a<<F
    z=np.zeros_like(d)
    for i in range(l):
        j=l-i-1
        neg=(rem<0).astype(np.int64)
        s=1-2*neg
        # exact fixed point trial (2*ctr+s*2^j)*2^j / 2^(2F-f)
        v=2*ctr+(s<<j)
        t=2*F-f-j
        if t<=0:u=v<<-t
        else:
            rr=(v>>(t-1))&1
            if rule==1 and i>=7:rr=np.where(neg,(v>>(t-2))&1,rr)
            if rule==2 and i>=7:rr=np.where(neg,rr,(v>>(t-2))&1)
            u=(v>>t)+rr
        ctr+=s<<j
        z=2*z+(1-neg)
        rem-=s*u
        if counts is not None:counts['wrap_cr']+=int(np.sum(sg(rem,b0-i-1)!=rem))
        rem=sg(rem,b0-i-1)
    z=2*z+(rem>=0)-(1<<l)
    return z,rem
def div(d,m,r,t,sh,f,rule=0,offset=0,counts=None,name='d'):
    """Signed nonrestoring division; output approximates r*2^sh/d.
    Input has t+m+4 wires. Exact prefix collapsed algebraically."""
    assert np.all(sg(r,t+m+4)==r)
    r=(r<<f)+offset
    assert np.all(np.abs(r)<=d<<(t+f+1))
    u=np.minimum(r//(2*d),(1<<(t+f))-1)
    r-=(2*u+1)*d
    y=2*u+(r>=0)
    for j in range(1,sh-f+1):
        s=(r<0).astype(np.int64)
        if j==1:s1=s
        if j==2:s2=s
        a=d>>(j-1)&1
        b=d>>max(0,j-2)&1
        if rule==0:v=a
        elif rule==1:v=s if j==1 else 1-s if j==2 else np.where(s==s1,a,b)
        elif rule==2:v=1
        elif rule==3:v=s if j==1 else 1-s if j==2 else np.where(s==s2,b,a)
        elif rule==4:v=s if j==1 else 1-s if j==2 else a
        elif rule==5:v=1 if j<=2 else a
        elif rule==6:v=1-s if j==1 else s if j==2 else np.where(s==s1,a,b)
        elif rule==7:v=1-s if j==1 else s if j==2 else np.where(s==s1,b,a)
        elif rule==8:v=s if j==1 else 1-s if j==2 else np.where(s==s1,b,a)
        elif rule==9:v=1-s if j==1 else s if j==2 else a
        else:raise ValueError(rule)
        r-=(1-2*s)*((d>>j)+v)
        if counts is not None:counts['wrap_'+name]+=int(np.sum(sg(r,m+3-j)!=r))
        r=sg(r,m+3-j)
        y=2*y+(r>=0)
    return y,r
def ranges(counts,**args):
    if counts is not None:
        for k,a in args.items():
            counts[k+'_min']=min(counts.get(k+'_min',10**15),int(a.min()))
            counts[k+'_max']=max(counts.get(k+'_max',-10**15),int(a.max()))
def center(p,c=3,L=25,bias=0,cut=0,mode=0):
    # N0=c*2^L. Signed correction C to 2P. 
    if cut:p0=((p>>cut)<<cut)+(1<<(cut-1))
    else:p0=p
    u=-p0/float(1<<(L-1))
    v=c*(1<<L)*((1+(2*u+u*u)/c)**(-.5)-1)-2*p0
    z=np.rint(v+bias).astype(np.int64)
    if mode==1:z=2*np.rint((v+bias)*.5).astype(np.int64)
    if mode==2:z^=(z^(p>>cut))&1
    if mode==3:z=2*np.rint((v+bias-(p>>cut&1))*.5).astype(np.int64)+(p>>cut&1)
    return z
def run(x,m=6,c=3,F=14,f=5,e=2,rr=0,L=25,f2=2,r2=1,r3=0,f3=0,
        o2=None,o3=0,cut=0,bias=1,mode=0,counts=None,sh3=None,split=None,correction=None,pre=None,g=1):
    k,d,a,delta=norm(x,m,split)
    z,r=cr(d,a,delta,m,c,F,f,e,rr,counts,g)
    h=9-m
    sh=L-1-F-h
    p,t=div(d,m,~z,h+e+F-m-2,sh,f2,r2,1<<(f2-1) if o2 is None else o2,counts,'d2')
    C=center(p,c,L,bias,cut,mode) if correction is None else correction(p)
    U=2*p+C
    if sh3 is None:sh3=36-h-L-(c-1).bit_length()
    if pre is not None:U=pre(k,d,U)
    base=c<<L
    y,yrem=div(d,m,base+U,25-sh3,sh3,f3,r3,o3,counts,'main')
    ranges(counts,z=z,p=p,U=U,y=y,C=C)
    return k,d,z,p,U,y
def theta(y,k,c=3,L=25,m=6,sh3=None):
    if sh3 is None:sh3=36-(9-m)-L-(c-1).bit_length()
    w=(y<<k).astype(np.uint64)
    shift=64-(L+9-m+sh3)
    # per-angle rounding for powers of two divided by c
    if c&(c-1)==0:return w<<np.uint64(shift-(c.bit_length()-1))
    q=np.zeros_like(w)
    for j in range(36):
        q+=(w>>np.uint64(j)&np.uint64(1))*np.uint64((((1<<(shift+j))+c//2)//c)&MASK)
    return q
def audit(kw,limit=N,start=1):
    counts=Counter()
    for x in chunks(start,limit+1):
        k,d,z,p,U,y=run(x,counts=counts,**kw)
        goal,tol=ref(x)
        actual=theta(y,k,kw.get('c',3),kw.get('L',25),kw.get('m',6),kw.get('sh3'))
        e=(actual-goal).view(np.int64)
        slack=tol-np.abs(e)
        if int(slack.min())<counts.get('margin',2**64):
            counts['margin']=int(slack.min());counts['margin_x']=int(x[slack.argmin()])
        a=np.abs(e)/tol
        if a.max()>counts['ratio']:
            counts['ratio']=float(a.max());counts['worst_x']=int(x[a.argmax()])
        counts['fail']+=int(np.sum(slack<0));counts['n']+=len(x)
    return dict(counts)
if __name__=='__main__':
    for kw in [dict(),dict(r3=1),dict(r3=2),dict(f=6,r3=1),dict(f=6,r3=1,f2=3,f3=1)]:
        print(kw,audit(kw),flush=True)
