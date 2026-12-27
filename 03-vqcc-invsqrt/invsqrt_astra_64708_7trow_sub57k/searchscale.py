# SPDX-License-Identifier: Apache-2.0
"""Derive a low-rank classifier, optionally over one additional product."""
from core import *
from logic import factors
import ctypes as C
from itertools import combinations

def fit(inputs,target,hidden=False,count=4096):
    dll=C.CDLL(str(ROOT/'tmp'/'screen.dll'))
    fn=dll.project_fit
    fn.argtypes=[C.c_void_p,C.c_int,C.c_int,C.c_int,C.c_int,C.c_void_p]
    rows=target.astype(np.uint32)<<31
    for i,arr in enumerate(inputs):
        rows|=arr.astype(np.uint32)<<i
    v=np.zeros(36,np.uint32);n=len(inputs)
    score=fn(rows.ctypes.data,n,len(rows),int(hidden),count,v.ctypes.data)
    assert 0<=score<=15,score
    def taps(a):return [i for i in range(n) if int(a)>>i&1]
    aa=[taps(v[j]) for j in range(2)] if hidden else []
    xs=inputs[:]
    if aa:
        a,b=[np.bitwise_xor.reduce([inputs[i] for i in ax],axis=0) for ax in aa]
        xs.append(a&b)
    terms=([[]] if int(v[2])&1 else [])+[[j] for j in range(len(xs)) if int(v[2])>>(j+1)&1]
    terms+=[[a,b] for a,b in combinations(range(len(xs)),2) if int(v[3+a])>>b&1]
    assert len(factors(terms)[1])==score
    z=np.zeros_like(target,dtype=np.int64)
    for term in terms:
        a=np.ones_like(z)
        for j in term:a&=xs[j]
        z^=a
    assert np.array_equal(z,target)
    print('classifier',n,hidden,score,flush=True)
    return aa,[[],terms]
