# Astra 97. Use the private native build and shared single-threaded linear algebra.
# SPDX-License-Identifier: Apache-2.0
# Astra 93, column utilities from Astra 89.
import numpy as np
import leader as lead
def pack(x):return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')
def unpack(x,n):return np.unpackbits(np.frombuffer(x.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n]
bits=lead._bits
xor=lambda a,m:lead._mul_basis(m,a)
def gd(y):return (y>>6)^((y>>5)&1)
def ends(y,k):
    nxt=y[:,5*k:5*k+5]
    return (np.zeros_like(nxt) if not k else y[:,5*k-5:5*k]),nxt
def dbits(q):return ((q[:,:,None]>>np.arange(6))&1).astype('u1').reshape(len(q),30)
def mixes(v,M):
    a=np.arange(len(v));return v^v[a%M]^v[a//M*M]^v[0]
def colbasis(V):
    b={};ix=[];out=[]
    for j,c in enumerate(V.T):
        v=pack(c);a=lead._solve(b,v)
        if a is None:
            a=1<<len(ix);lead._add(b,v,a);ix.append(j);out.append(0)
        for k in bits(a):out[k]|=1<<j
    return ix,out
