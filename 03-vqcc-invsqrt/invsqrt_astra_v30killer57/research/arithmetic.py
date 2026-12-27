# SPDX-License-Identifier: Apache-2.0
"""Signed integer arithmetic and exact reference phases. No stored answers."""
import math, json, numpy as np
from pathlib import Path
N=3133452
def reference(x):
    rs=[math.isqrt((1<<130)//int(i)) for i in x]
    return np.array([((i+1)>>1)&((1<<64)-1) for i in rs],np.uint64),np.array([i>>25 for i in rs],np.int64)

def norm(x,m):
    k=(21-np.floor(np.log2(x)).astype(np.int64))//2
    n=x<<(2*k)
    q=np.sqrt(n>>(20-2*m)).astype(np.int64)
    assert np.all((q*q<<(20-2*m)<=n)&(n<((q+1)**2<<(20-2*m))))
    d=2*q+1
    return k,d,n-(d*d<<(18-2*m))

def div(d,m,a,top,rows,frac,offset=0,rule=0,check=None,wrap=True):
    # Closed form for all exact quotient digits up to t=-frac.
    r=(a<<frac)+offset
    assert np.all(np.abs(r)<=d<<(top+frac+1))
    h=np.minimum(r//(2*d),(1<<(top+frac))-1)
    r-=(2*h+1)*d
    y=2*h+(r>=0)
    for j in range(1,rows-top-frac):
        s=(r<0).astype(np.int64)
        if j==1:ref=s
        b1=d>>(j-1)&1
        b2=d>>max(0,j-2)&1
        if rule==9:c=b1
        elif j==1:c=s
        elif j==2:
            if rule==1:ref=1-s
            c=1-s
        elif j>=rule and 2<=rule<=8:c=b1
        else:c=np.where(s==ref,b1,b2)
        r-=(1-2*s)*((d>>j)+c)
        lim=1<<(m+2-j)
        if check is not None:check.append(int(np.count_nonzero((r>=lim)|(r< -lim))))
        if wrap:r=((r+lim)&(2*lim-1))-lim
        y=y*2+(r>=0)
    return y,r

def front(x,m,f1=5,f2=None,inv=0,off1=0,off2=0,rule=0,check=None,wrap=True):
    k,d,a=norm(x,m)
    if f2 is None:f2=8-m
    rows=25-m
    u,r=div(d,m,a if inv else -a,19-2*m,rows,f1,off1,rule,check,wrap)
    if inv:u=~u
    p,r=div(d,m,u,rows-m-3,rows,f2,off2,rule,check,wrap)
    return k,d,u,p

def main(d,m,U,rule=0,check=None,wrap=True):
    return div(d,m,(1<<27)+U,25-m,26,0,rule=rule,check=check,wrap=wrap)

def pair_table(m,cut=4,cb=None):
    if cb is None:cb=20-2*m
    w=25-m
    p=np.arange(-(1<<w),1<<w,dtype=np.int64)
    z=p^(p>>w)
    t=26-cut
    acc=(3*((1<<w)-1)*z)>>t
    neg=(3*(2*z+1))>>t
    acc+=(p<0)*neg
    keep=drop=0
    for i in range(w):
        for j in range(i+1,w):
            if i+j<t:drop+=3<<(i+j)
            else:
                acc-=(3<<(i+j-t))*(((z>>i)^(z>>j))&1)
                keep+=1
    h=w+1-cb
    u=(((p>>h)<<h)+(1<<(h-1)))*2.**-25
    extra=np.rint((2**27)*(5/16*u**3+35/128*u**4+63/256*u**5)-drop*2.**-27).astype(np.int64)
    return np.roll(((acc+(1<<(cut-1)))>>cut)+extra,1<<w),keep,int(neg.max())

def top_check(d,y,m):
    out={}
    for i in [21,20]:
        for j in [20,19]:
            if j>=i:continue
            key=((d>>1)&((1<<m)-1))*2+((y>>j)&1)
            z=(y>>i)&1
            tb=np.zeros(2<<m,np.uint8)
            np.bitwise_or.at(tb,key,(1<<z).astype(np.uint8))
            out[f'y{27-i}_from_v_y{27-j}']=dict(occupied=int((tb>0).sum()),conflicts=int((tb==3).sum()),first_v=np.flatnonzero(tb==3)[:6].tolist())
    return out

def audit(m):
    x=np.arange(1,N+1)
    check=[]
    k,d,u,p=front(x,m,check=check,wrap=False)
    h,npair,neg=pair_table(m)
    U=2*p+h[p]
    y,r=main(d,m,U,check=check,wrap=False)
    pp=np.unique(p)
    rr=len(pp)-len(np.unique(2*pp+h[pp]))
    f=1<<(26-m)
    o=dict(m=m,pair_count=npair,negative_term_max=neg,tail_overflows=check,unique_p=len(pp),collisions=rr,
        ranges={name:[int(b.min()),int(b.max())] for name,b in zip(['D1','P','U','Y'],[u,p,U,y])},
        u_out=np.flatnonzero((U>=f)|(U< -f))[:10].tolist(),y_out=np.flatnonzero((y>=1<<26)|(y<1<<25))[:10].tolist(),implicit=top_check(d,y,m))
    from angles import lp
    tar,tol=reference(x)
    w=y<<k
    for bits in (32,33):
        a=lp(w if bits==33 else ((w+1)&~1),tar,tol,bits)
        o['ideal'+str(bits)]=a
    print(json.dumps(o,indent=2),flush=True)
    Path(f'evidence/dossier{m}.json').write_text(json.dumps(o,indent=2)+'\n')

if __name__=='__main__':
    Path('evidence').mkdir(exist_ok=True)
    for m in (6,7):audit(m)
