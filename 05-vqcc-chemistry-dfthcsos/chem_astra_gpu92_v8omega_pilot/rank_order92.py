# SPDX-License-Identifier: Apache-2.0
"""Exact repricing of per-bit proxies for exchanges between any two 32-address blocks."""
from codes92 import *
def presort(y,h,b,p,attempt):
    n,nodes,j=y.shape
    dep=nodes-1
    price=np.empty((n,dep,5,6),'f4')
    for k in range(dep):
        a,bits=y[:,k],y[:,k+1]
        for bit in range(6):
            def distance(v):
                l=v%(1<<bit)
                return np.minimum(l+1,(1<<bit)-l)
            cost=np.minimum(h[:,k]*distance(a)**2,h[:,k+1]*distance(bits)**2)
            price[:,k,:,bit]=np.where(((a.astype(int)^bits.astype(int))>>bit)&1,-1.,1.)*(cost*1.e6)**(.7 if attempt==0 else .44)
    order=np.arange(n,dtype='i4')
    if attempt:
        rng=np.random.default_rng(92+attempt)
        for i,j in [(0,76)]+[(s,s+b) for s in range(76,n,b)]:rng.shuffle(order[i:j])
    lib=ct.CDLL(str(HERE/'swaps92.dll'))
    lib.swaps(n,dep,b,ptr(price),ptr(p),ptr(order),4,902+attempt)
    return order
