# SPDX-License-Identifier: Apache-2.0
"""4|7 cover solver. Integers are packed little-endian binary vectors."""
from pathlib import Path
import numpy as np
from random import Random
from functools import reduce
from operator import xor
from ctypes import CDLL,c_int,c_uint64,c_uint32,POINTER
import os,sys,json,time

def bits(x):
    while x:
        a=x&-x
        yield a.bit_length()-1
        x^=a
def mul(x,M):
    return reduce(xor,(M[i] for i in bits(x)),0)
def add(S,x,y):
    while x:
        t=x.bit_length()-1
        p=S.get(t)
        if p is None:
            S[t]=(x,y)
            return
        x^=p[0];y^=p[1]
    return y
def solve(S,x):
    y=0
    while x:
        p=S.get(x.bit_length()-1)
        if p is None:return
        x^=p[0];y^=p[1]
    return y
def span(v):
    S={}
    for i,x in enumerate(v):add(S,x,1<<i)
    return S
def kernel(cols):
    S={}; N=[]
    for i,x in enumerate(cols):
        z=add(S,x,1<<i)
        if z is not None:N.append(z)
    return N
def perp(rows,n):
    S=span(rows)
    out=[]
    for i in range(n):
        if i not in S:out.append(1<<i)
        else:
            x=S[i][0]
            for j,v in enumerate(out):
                if (x&v).bit_count()&1:out[j]|=1<<i
    return out
A=1219
ALL=(1<<A)-1
AH=(1<<76)-1
AL=(1<<15)-1
CODED=[2,3,4,6,8,9,10,12,13,14]
def pack(a):return int.from_bytes(np.packbits(a,bitorder='little').tobytes(),'little')
def wordcols(d):
    return [pack((d[:,j]>>t)&1) for j in range(5) for t in range(7)]
def deadmask(w,tree):
    live=np.zeros((A,76),bool);live[:,0]=1
    out=np.zeros_like(w,bool)
    for i,(a,b) in enumerate(tree):
        out[:,i]=~live[:,a]
        live[:,b]=live[:,a] & (w[:,i]%64!=0)
        live[:,a]&=w[:,i]%64!=32
    return out

def targets(W,k):
    return wordcols(W[:,5*k:5*k+5]^(W[:,5*(k-1):5*k] if k else 0))
NB=153
ALLH=(1<<NB)-1
FREE=[ALLH]+[sum(((i>>b)&1)<<i for i in range(NB)) for b in range(8)]
