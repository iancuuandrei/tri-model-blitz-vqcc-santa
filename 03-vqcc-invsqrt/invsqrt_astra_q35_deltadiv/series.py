# SPDX-License-Identifier: Apache-2.0
"""Centered signed digit expansion of the inverse correction, in units of 2^-27."""
from collections import Counter
import numpy as np
from functools import lru_cache

def inverse_h(u):
    v=u/(1<<27)
    # x - 2^26(1-(1+x/2^27)^(-2)), rewritten to avoid cancellation
    return (u*v)*(1.5+v)/(1+v)**2

def fwht(a):
    y=a.copy()
    b=1
    while b<len(a):
        u=y.reshape(-1,2*b)
        l=u[:,:b].copy()
        u[:,:b]+=u[:,b:]
        u[:,b:]=l-u[:,b:]
        b*=2
    return y/len(a)

@lru_cache(None)
def series(m,guard=0,mode=0):
    top=25-m
    grid=1<<guard
    coeffs={}
    res=[]
    for p in range(top, max(0,25-top-guard-1),-1):
        ind=np.arange(1<<(top-p+1))
        values=((1<<(top+1)) - ((ind*2+1)<<p)).astype(float)
        w=fwht(inverse_h(values))*grid
        # a product of signs equals 1 minus twice the parity.
        cur={mask<<p:int(np.rint(-2*w[mask])) for mask in np.flatnonzero(abs(w)>=0.25) if mask}
        if mode:
            for a in set(cur)|set(coeffs):
                if a and a%(1<<(p+1))==0:
                    if abs(-2*w[a>>p]-coeffs.get(a,0)) < mode:cur[a]=coeffs.get(a,0)
        cur[0]=int(np.rint(w[0]-sum(cur.values())*.5))
        delta={int(i):cur.get(i,0)-coeffs.get(i,0) for i in sorted(set(cur)|set(coeffs)) if cur.get(i,0)!=coeffs.get(i,0)}
        coeffs=cur
        res.append((p,delta))
    return res

def ho(p0,m,guard=0,mode=0,bias=0):
    # The lower quotient bit is the center of the DIV2 bin.
    r=((2*p0+1)<<guard)+bias
    val=np.zeros_like(p0)
    sig={}
    for j,diff in series(m,guard,mode):
        neg=(r<0).astype(np.int64)
        sig[j]=neg
        val+=(1-2*neg)<<j
        r-=(1-2*neg)<<(j+guard)
        for mask,n in diff.items():
            if mask==0:r+=n;continue
            bits=np.zeros_like(p0)
            for i in range(mask.bit_length()):
                if mask>>i&1:bits^=sig[i]
            r+=n*bits
        # width j+2+guard
        lim=1<<(j+1+guard)
        r=(r+lim)%(2*lim)-lim
    for j in range(j-1,-1,-1):
        neg=(r<0).astype(np.int64)
        val+=(1-2*neg)<<j
        r-=(1-2*neg)<<(j+guard)
        lim=1<<(j+1+guard)
        r=(r+lim)%(2*lim)-lim
    return val-(r<0)

def cost(m,g=0,mode=0):
    print('cost',m,g,mode)
    for p,delta in series(m,g,mode):
        print(p,[(tuple(i for i in range(q.bit_length()) if q>>i&1),int(v)) for q,v in delta.items()])
    P=np.arange(-(1<<(25-m)),round((1-1/(1+2**(-m-1))**2)*2**25),17,dtype=np.int64)
    U=ho(P,m,g,mode)
    V=(1<<27)*((1-(P*2+1)/(1<<26))**-.5-1)
    er=U-V
    print('HO',m,g,mode,'error',er.min(),er.max(),np.std(er), 'col',len(U)-len(np.unique(U)),'top',U.max())

if __name__=='__main__':
    import sys
    for m in (6,5):cost(m,int(sys.argv[1]),float(sys.argv[2]))
