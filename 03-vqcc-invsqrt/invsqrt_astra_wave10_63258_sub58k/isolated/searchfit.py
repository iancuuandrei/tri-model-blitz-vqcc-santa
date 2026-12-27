# SPDX-License-Identifier: Apache-2.0
"""All-domain integer phase fitting for exact binary tokens and complement choices."""
import os,math,numpy as np,json
from pathlib import Path
from scipy.optimize import linprog
from numeric import reference,frontend,main

from hsearch import spec
ROOT=Path(__file__).resolve().parent
TEMP=ROOT/'tmp'
N=3133452
def data(tag):
    TEMP.mkdir(exist_ok=True)
    file=TEMP/(tag+'.npz')
    if not file.exists():
        k=np.empty(N,np.int8);q=np.empty(N,np.int16);p=np.empty(N,np.int32)
        for i in range(0,N,125000):
            x=np.arange(i+1,min(i+125000,N)+1,dtype=np.int64)
            if tag=='root': a,b,c=frontend(x)
            else: raise ValueError(tag)
            w=slice(i,i+len(x))
            k[w],q[w],p[w]=a,b,c
        np.savez(file,k=k,q=q,p=p)
    ref=TEMP/'ref.npz'
    if not ref.exists():
        tar=np.empty(N,np.uint64);tol=np.empty(N,np.int64)
        for i in range(0,N,125000):
            x=np.arange(i+1,min(i+125000,N)+1,dtype=np.int64)
            w=slice(i,i+len(x))
            tar[w],tol[w]=reference(x)
        np.savez(ref,tar=tar,tol=tol)
    with np.load(file) as h,np.load(ref) as f:return h['k'],h['q'],h['p'],f['tar'],f['tol']


def charge(n,m):
    return n/4*(.56*math.log2(2**64*n/(math.pi*m))+5.3) if m>0 else None
