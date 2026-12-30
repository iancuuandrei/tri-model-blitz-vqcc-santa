# SPDX-License-Identifier: Apache-2.0
"""Exact inverse sign transport on a proper prefix, including zero-amplitude subtrees."""
import numpy as np
from coupled import decode as rays
def rephase(x,e,stop):
    # For child output signs p,c, multiply theta by p*c, then remove
    # integer half-turns. Propagate their parity into the incoming edge.
    y=x.copy()
    sign=np.ones((len(x),76),np.int8)
    for k in range(stop-1,-1,-1):
        p,c=e[k]
        v=x[:,k]*sign[:,p]*sign[:,c]
        turns=np.floor((v+32)/64)
        a=v-turns*64
        flip=a < -32
        a[flip]+=64
        turns[flip]-=1
        y[:,k]=a
        sign[:,p]*=np.where(turns%2,-1,1).astype(np.int8)
    assert np.all((y[:,:stop]>=-32)&(y[:,:stop]<32))
    assert np.array_equal(x[:,stop:],y[:,stop:])
    err=float(np.max(abs(rays(x,e)-sign[:,0,None]*rays(y,e))))
    assert err<2e-11,err
    return y,dict(projector_sign_error=err,changed_gauges=int((abs(x-y)>1e-5).sum()))
def integer(x):
    q=np.rint(x)
    assert abs(q-x).max(initial=0)<2e-9 and q.min(initial=0)>=-32 and q.max(initial=0)<=31
    return q
def grid(x):
    return (integer(x).astype(int)%128).astype('u1')

