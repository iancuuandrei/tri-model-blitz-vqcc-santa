# SPDX-License-Identifier: Apache-2.0
"""Independent integer arithmetic and exact 64-bit target generation."""
from pathlib import Path
import math
import numpy as np
ROOT=Path(__file__).resolve().parent
LIMIT=3133452
def wrap(x,n):
    h=1<<(n-1)
    return ((x+h)&(2*h-1))-h

def root(x):
    k=(21-np.floor(np.log2(x)).astype(np.int32))//2
    n=x<<(2*k)
    q=np.sqrt(n>>6).astype(np.int32)
    return k,q,n-16*(2*q+1)**2

def divide(z,d,t,f,rule='m',n=18):
    """Fixed odd divisor with f guard places. Exact aligned rows batched using floor division."""
    a=t+f
    v=z<<f
    # After the complete exact rows the remainder is v minus an odd multiple of d.
    h=v//(2*d)
    v-=d*(2*h+1)
    w=2*h+(v>=0)
    for j in range(1,n-a):
        s=(v<0).astype(np.int32)
        if j==1:
            c=s
        else:
            lo=(d>>(j-2))&1
            near=(d>>(j-1))&1
            c=np.where(s,near,lo) if rule[j-2:j-1]=='m' or rule=='m' else near
        v=wrap(v-(1-2*s)*((d>>j)+c),10-j)
        w=2*w+(v>=0)
    return w,v

def front(x,f=4,first='m',second='m',code=(0,0,0,0)):
    k,q,r=root(x)
    d=2*q+1
    a,low1=divide(r,d,5,f,first)
    b=~a
    p,low2=divide(b,d,8,1,second)
    p^=np.array(code,dtype=np.int32)[np.maximum(0,k-7)]
    return k,q,r,b,p,low1,low2

def main(q,u):
    d=2*q+1
    v=(1<<27)+u
    h=v//(2*d)
    v-=d*(2*h+1)
    y=2*h+(v>=0)
    for j in range(1,8):
        s=(v<0).astype(np.int32)
        if j==2: ref=s
        lo=(d>>max(j-2,0))&1
        near=(d>>(j-1))&1
        if j==1:c=s
        elif j==2:c=s^1
        elif j<=4:c=np.where(s==ref,lo,near)
        elif j==5:c=near|(s^ref^lo)
        elif j==6:c=near
        else:c=(d>>7)&1
        p=int(j==7)
        v=wrap(v-(1-2*s)*(((d>>(j+p))+c)<<p),10-j)
        y=2*y+(v>=0)
    return y,v

def target(x):
    r=(math.isqrt((1<<130)//int(i)) for i in x)
    a=np.fromiter((((v+1)>>1)&((1<<64)-1) for v in r),np.uint64,len(x))
    b=(a>>24).astype(np.int64)
    b[x==1]=1<<40
    # Exact floor, including the case where nearest-integer rounding crossed a tolerance boundary.
    s=np.flatnonzero((a&((1<<24)-1))==0)
    for i in s:b[i]=math.isqrt((1<<130)//int(x[i]))>>25
    return a,b

def pair(T, stop=13, cube=5, off=0, parity=True):
    # T = P >> 7, midpoints in 128-unit bins.
    z=[None,(T>>11)&1]+[1^((T>>(12-j))&1) for j in range(2,13)]
    sq=T*0+3072
    for i in range(1,7):
        for j in range(i+1,13):
            for d in (13,12):
                if i+j<=d: sq-=(z[i]^z[j])<<(d-i-j)
    p=((T>>(12-cube))*(1<<(19-cube))+(1<<(18-cube)))/float(1<<25)
    corr=sq+np.rint((1<<27)*(5/16*p**3+35/128*p**4)).astype(np.int32)+off
    return (corr&~1)|(T&1) if parity else corr

def eval_c(x,corr,f=4,first='m',second='m',code=(0,0,0,0)):
    k,q,r,b,p,*rest=front(x,f,first,second,code)
    u=2*p+corr[(p>>7)+2048]
    y,v=main(q,u)
    return k,q,p,u,y,v

if __name__=='__main__':
    xs=np.arange(1,LIMIT+1,dtype=np.int32)
    for f in (4,5):
        for a,b in [('m','m'),('r','r'),('r','m'),('m','r')]:
            k,q,r,B,p,l1,l2=front(xs,f,a,b)
            n=xs<<(2*k)
            z=(1<<27)*((8*q+4)/np.sqrt(n)-1)
            t=p/float(1<<25)
            err=2*p+2**27*(3/8*t**2+5/16*t**3+35/128*t**4)-z
            print(f,a,b,p.min(),p.max(),np.round([err.min(),err.mean(),err.max()],3),np.unique(l1),np.unique(l2),flush=True)
            for cb in (4,5):
                C=pair(np.arange(-2048,2048),cube=cb)
                u=2*p+C[(p>>7)+2048]
                print('HO',cb,np.round([(u-z).min(),(u-z).mean(),(u-z).max()],3),u.min(),u.max(),flush=True)

