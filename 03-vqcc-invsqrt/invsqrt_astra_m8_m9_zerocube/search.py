# SPDX-License-Identifier: Apache-2.0
from sieve import *
from math import comb
from itertools import combinations,permutations

def series(m,cr,L,g=1,deg=4,clock=None,trim=0):
    # Walsh expansion at the midpoint of each high slice.
    b=27-m-L
    t=np.arange(-(1<<(b-1)),1<<(b-1),dtype=np.int64)
    x=(t+.5)*(2.**(L-27))
    fac=[0,0,1,1,1,1] if cr else [0,0,1.5,2.5,35/8,63/8]
    y=sum(fac[i]*x**i for i in range(2,deg+1))*(2.**(27+g))
    a=np.roll(y,len(t)//2)
    for i in range(b):
        z=a.reshape(-1,2,1<<i)
        h=z[:,0,:].copy();w=z[:,1,:].copy()
        z[:,0,:]=(h+w)*.5
        z[:,1,:]=(h-w)*.5
    k=np.rint(-2*a).astype(i64)
    km={int(i):int(k[i]) for i in np.flatnonzero(k) if i and (not clock or (i&-i)>=1<<(b-clock) or int(i).bit_count()==2)}
    # Optionally omit small tail coefficients.
    if trim:km={i:v for i,v in km.items() if abs(v)>trim or i.bit_count()==2}
    h=sum(v*((np.bitwise_count((t&i).astype(np.uint32))&1).astype(i64)) for i,v in km.items())
    bias=int(np.rint(np.mean(y-h)))
    return t,h,bias,km,y

