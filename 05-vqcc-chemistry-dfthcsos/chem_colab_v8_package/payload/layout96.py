# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Geometry-only edge order, constrained to commute and to preserve the special tail."""
import numpy as np,ctypes as ct
from pathlib import Path
from physics import splitmass
def improve(e,h,initial,chains,fixed,seed,iters=8100):
    lib=ct.CDLL(str(Path(__file__).with_name(('layout96.dll' if __import__('os').name=='nt' else 'layout96.so'))))
    lib.price96.restype=ct.c_double
    logh=np.ascontiguousarray(np.log2(np.maximum(1.e-16,h)),'f8')
    wt=np.ones(len(h),'f8');wt[:76]=1.75 if seed%3 else .85
    used={};constraints=[]
    for j,pair in enumerate(e):
        for v in pair:
            if v in used:constraints.append((used[v],j))
            used[v]=j
    before,after=np.asarray(constraints).T
    groups=np.full(75,-1)
    for i,c in enumerate(chains):groups[5*c['start']:5*c['stop']]=i
    perm=np.ascontiguousarray(initial,'i4')
    inverse=perm.argsort()
    def cost(i):
        ch=chains[i]
        width=5*(ch['stop']-ch['start']);k=30-ch['mode']
        return lib.price96(len(h),width,k,ct.c_void_p(logh.ctypes.data),ct.c_void_p(perm[5*ch['start']:].ctypes.data),ct.c_void_p(wt.ctypes.data))
    prev=np.array([cost(i) for i in range(len(chains))])
    first=now=prev.sum()
    best=(now,perm.copy())
    rng=np.random.default_rng(seed)
    for temp,(a,b) in zip(np.geomspace(.008,.000001,iters),rng.integers(1,75-fixed,(iters,2))):
        if a==b or groups[a]==groups[b] and (groups[a]==-1 or a%5==b%5):continue
        i,j=perm[a],perm[b]
        inverse[i],inverse[j]=b,a
        if not np.any(inverse[before]>=inverse[after]):
            perm[a],perm[b]=j,i
            z=prev.copy()
            for g in set([groups[a],groups[b]])-{-1}:z[g]=cost(g)
            total=z.sum()
            if total<now or rng.random()<np.exp((now-total)/max(1.e-24,temp*now)):
                now=total;prev=z
                if now<best[0]:best=(now,perm.copy())
                continue
            perm[a],perm[b]=i,j
        inverse[i],inverse[j]=a,b
    assert np.array_equal(splitmass(e)[best[1]],splitmass(e[best[1]]))
    print('layout',first,best[0],best[0]/first,flush=True)
    return best[1]

