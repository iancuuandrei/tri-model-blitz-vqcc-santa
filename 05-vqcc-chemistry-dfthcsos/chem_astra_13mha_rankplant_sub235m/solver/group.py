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
def project(v,n,phi):
    return [reduce(xor,(x>>a for a in v),0)&((1<<n)-1) for x in phi]
def space(phi,n,b):
    # Upper bound on disjoint planes and their span. Avoid expensive field
    # elimination until a certificate can attain the desired price.
    N=b*n; u=N-len(phi)
    p=0;S={}; mask=(1<<n)-1
    for s in range(1,1<<b):
        sh=[n*j for j in bits(s)]
        K=perp(project(sh,n,phi),n)
        if len(K)<2:continue
        p+=len(K)//2
        w=sum(1<<j for j in sh)
        for y in K:add(S,w*y,0)
    return min(p*2,len(S))
def paired(phi,n,b,rng,precheck=True):
    if not phi:
        # A pair of odd-dimensional outputs uses three planes on its final
        # 2 x 3 rectangle. This attains the full-space parity bound.
        out=[]
        for i in range(b):
            for t in range(n%2*3,n,2):out.append((1<<i,1<<t,2<<t))
        if n%2:
            for i in range(0,b-1,2):out.extend([(1<<i,1,2),(2<<i,1,4),(3<<i,2,4)])
            if b%2:out.extend([(1<<(b-1),1,2),(1<<(b-1),4,0)])
        return out
    if precheck and space(phi,n,b)<((n*b-len(phi))&~1):return
    # Local rank-two cover. For every fan s, the low vectors y must
    # annihilate the restriction of phi to s. Greedy independent pairs
    # are checked in the full n*b space. A failed trial relaxes phi.
    D=n*b-len(phi)
    if D%2:return
    available=[]
    for s in range(1,1<<b):
        axes=[j*n for j in bits(s)]
        K=perp(project(axes,n,phi),n)
        if len(K)>1:available.append((s,sum(1<<j for j in axes),K))
    for trial in range(10):
        S={};out=[]
        rng.shuffle(available)
        for s,f,K in available:
            order=K.copy()
            rng.shuffle(order)
            for h in range(len(order)-1):
                if rng.getrandbits(1):order[h]^=order[h+1]
            old=S.copy();buf=[]
            for y in order:
                if add(S,f*y,0) is None:
                    buf.append(y)
                    if len(buf)==2:
                        out.append((s,*buf));buf=[];old=S.copy()
                        if len(S)==D:return out
            S=old
    return None

def good_extension(null,n,b,seed,quota=4):
    # For W of codimension n, an extra row with syndrome v cuts the
    # dual dimension by one. For each fan-out the low kernel gains a
    # dimension exactly when v is in the image. Count all 2^n at once.
    assert len(null)==n
    score=np.zeros(1<<n,dtype=np.int16)
    for s in range(1,1<<b):
        col=project([j*n for j in bits(s)],n,null)
        K=kernel(col)
        if not len(K)%2:continue
        good=np.ones(1<<n,dtype=bool)
        for row in K:good&=PAR[row][:(1<<n)]
        score+=good
    score[0]=-1
    best=int(score.max())
    # Fast paths prefer more flexible sets.
    for count in range(best,-1,-1):
        cand=np.flatnonzero(score==count)
        seed.shuffle(cand)
        for v in cand[:min(len(cand),quota)]:
            if not v:continue
            u=int(v).bit_length()-1
            q=[x^null[u] if (v>>i)&1 else x for i,x in enumerate(null) if i!=u]
            if space(q,n,b)>=n*b-len(q):
                yield q
                quota-=1
                if not quota:return
        if count<=best-3:break

class ParityMasks:
    def __init__(self):self.idx=np.arange(1<<15,dtype=np.uint16)
    def __getitem__(self,k):return np.bitwise_count(self.idx & k)%2==0
PAR=ParityMasks()

def expand(rows,phi,n,b,rng):
    # Recover the two bank controls of every chosen plane.
    products=paired(phi,n,b,rng,False)
    if products is None:return
    fs=[];terms=[]
    for s,y,z in products:
        f=sum(1<<(j*n) for j in bits(s))
        fs.extend([f*y,f*z])
    S=span(fs)
    assert len(S)==n*b-len(phi)
    high=[0]*len(fs)
    for h,row in enumerate(rows):
        v=solve(S,row)
        assert v is not None and mul(v,fs)==row
        for i in bits(v):high[i]|=1<<h
    for i,(s,y,z) in enumerate(products):
        terms.append((s,y,z,*high[2*i:2*i+2]))
    return terms

def trial38(rng,b=6,n=15):
    rows=[rng.getrandbits(n*b) for i in range(75)]
    F=perp(rows,n*b)
    if len(F)!=n:return
    for phi in good_extension(F,n,b,rng):
        out=expand(rows,phi,n,b,rng)
        if out is not None:return len(out)
if __name__=='__main__':
    r=Random(882)
    start=time.time()
    for i in range(10):
        print(i,trial38(r),time.time()-start,flush=True)
