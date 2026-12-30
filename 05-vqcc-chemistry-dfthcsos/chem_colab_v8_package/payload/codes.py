# Colab V8 adaptation, Apache-2.0
# Astra 96: expanded trellis domain via trellis96.cpp.
# Modified 2026 V7-APEX: optional memory-efficient traceback.
# SPDX-License-Identifier: Apache-2.0
"""Paired, canonical, signed-grid codebook projection. Also used on M24."""
# V5 uses the local native library on arbitrary legal rectangles.
import numpy as np, ctypes
from pathlib import Path
HERE=Path(__file__).resolve().parent
from scipy.optimize import linear_sum_assignment
import os
lib=ctypes.CDLL(str(HERE/(('trellis96.dll' if __import__('os').name=='nt' else 'trellis96.so'))))
lib.project.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*7+[ctypes.c_int,ctypes.c_double]
lib.project.restype=ctypes.c_int
def lookup(P):
    return np.bitwise_xor.reduce((((np.arange(64)[:,None]>>np.arange(6))&1)[None,:,:]*P[:,None,:]).astype('u2'),axis=2)
def parity(q,P):
    return np.bitwise_xor.reduce(lookup(P)[np.arange(q.shape[1]),q&63],axis=1)
def masks(k,seed,paired=True,lanes=5,mode=0):
    rng=np.random.default_rng(seed)
    P=np.zeros((lanes,6),dtype='u2')
    for j in range(lanes):
        d=min(k,6)
        order=rng.permutation(k)
        for t in range(d): P[j,t]=(1<<order[t])|sum(int(rng.integers(2))<<x for x in order[:t])
        if mode==1:P[j,d:]=rng.integers(0,1<<k,size=6-d)
    if mode==2:
        for j in range(lanes):
            b0=1<<(j%k) if j<k else int(rng.integers(1,1<<k))
            P[j,0]=b0
            P[j,1:]=rng.integers(0,1<<k,size=5)
    if k>6:
        P[:,:]=rng.integers(1,1<<k,size=P.shape)
    return np.tile(P,(2 if paired else 1,1))
def solve(q,g,h,P,k,goals=None,radius=6,floor=.03):
    q=np.ascontiguousarray(q,dtype='u1')
    g=np.ascontiguousarray(g,dtype='f8');h=np.ascontiguousarray(h,dtype='f8')
    n,m=q.shape
    L=np.ascontiguousarray(lookup(P),'u2')
    assert g.shape==h.shape==q.shape and L.shape==(m,64) and L.max()<1<<k and np.all(q>>6==(q>>5)&1)
    price=np.empty((n,1<<k))
    new=np.empty_like(q)
    if goals is not None:
        goals=np.ascontiguousarray(goals,'u2')
        assert goals.shape==(n,) and goals.max()<1<<k
    code=lib.project(n,m,k,q.ctypes.data,g.ctypes.data,h.ctypes.data,L.ctypes.data,price.ctypes.data,
                  None if goals is None else goals.ctypes.data,new.ctypes.data,radius,floor)
    if code or (price.max()>1e90 and goals is None):
        if radius!=63:return solve(q,g,h,P,k,goals,63,floor)
        raise ValueError(('infeasible',k,code,P))
    if goals is None:return price
    assert np.array_equal(parity(new,P),goals)
    return new,price[np.arange(n),goals]
def targets(a,m):
    tags=np.bitwise_count(a.astype('u2')[:,None]&np.asarray(m,'u2'))&1
    return (tags@(1<<np.arange(len(m)))).astype('u2')
def assignment(cost,block):
    size=len(cost); ix=np.arange(size)
    take=ix.copy()
    for i,arr in enumerate(cost.reshape(-1,block,block)):
        take[i*block:i*block+block]=i*block+linear_sum_assignment(arr.T)[1]
    return cost[take,ix%block].sum(),take
def match(plans,start,block,n,tag):
    a=np.arange(start,start+n); ir=np.arange(n)[:,None];ic=np.arange(n).reshape(-1,block).repeat(block,axis=0)
    cost=np.zeros((n,block))
    for p,t in zip(plans,tag): cost+=p['cost'][ir,t[ic]]
    return assignment(cost,block)
def search_assignment(plans,start,block,n,seed,tries=10):
    rng=np.random.default_rng(seed);a=np.arange(start,start+n)
    best=None
    for it in range(tries):
        mx=rng.choice(np.arange(1,64),size=sum(p['k'] for p in plans),replace=sum(p['k'] for p in plans)>63)
        if it%2:mx|=rng.integers(32,size=len(mx))<<6
        m=np.split(mx,np.cumsum([p['k'] for p in plans])[:-1])
        tags=[targets(a,t) for t in m]
        bill,take=match(plans,start,block,n,tags)
        if best is None or bill<best[0]:best=bill,take,m
    return best

def signed(q):return (q.astype(int)+64)%128-64

def separated(seed):
    """Five complementary 3-bit spans for the least significant increments.

    A pair of different lanes can supply any six-bit tag with low triples
    alone. Choose distinct lines in GF(8)^2, and randomize each line basis.
    """
    from resources import rank
    rng=np.random.default_rng(seed)
    def mul(x,y):
        v=0
        for _ in range(3):
            if y&1:v^=x
            y>>=1; x<<=1
            if x&8:x^=11
        return v
    out=[]
    for a in rng.choice(9,5,replace=False):
        span=[(x<<3 if a==8 else x|(mul(x,int(a))<<3)) for x in range(1,8)]
        cols=[]
        for j in rng.permutation(span):
            if rank(cols+[int(j)])>len(cols):cols.append(int(j))
        while len(cols)<6:
            v=int(rng.integers(1,64))
            if rank(cols+[v])>len(cols):cols.append(v)
        out.append(cols)
    for i,x in enumerate(out):
        for y in out[:i]:assert rank(x[:3]+y[:3])==6
    return np.tile(np.array(out,'u2'),(2,1))

