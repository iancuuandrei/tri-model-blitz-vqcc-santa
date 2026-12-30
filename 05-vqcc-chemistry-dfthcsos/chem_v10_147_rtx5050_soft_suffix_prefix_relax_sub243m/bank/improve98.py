# SPDX-License-Identifier: Apache-2.0
"""Jointly assign the terminal and regular edges using the legal topological order."""
from pathlib import Path
import numpy as np,ctypes as ct
from physics import splitmass
def soften_order(e,h,initial,spec,cfg):
    mode=cfg['improve']
    # Criterion changes only the search order, never a parity condition.
    weight,omega,local,exponent,seed,steps={
      1:(.075,.23,.09,.74,1009,9700),
      2:(.025,.42,.14,.77,913,10800),
      3:(.11,.15,.08,.66,1103,15000),
      4:(.025,.16,.09,.88,704,14000),
      5:(.06,.08,.06,.71,725,13100),
      6:(.055,.33,.13,.70,2077,12300),
      7:(.050,1.30,.26,.74,965,13600),
      8:(.070,2.50,.58,.69,1449,12700),
      9:(.121,1.78,.41,.81,2512,13900),
      10:(.20,3.8,1.40,.74,990,14400),
    }[mode]
    lib=ct.CDLL(str(Path(__file__).with_name('price98.dll')))
    lib.price98.restype=ct.c_double
    lib.price98.argtypes=[ct.c_int]*4+[ct.c_void_p]*3+[ct.c_double]*3+[ct.c_int]
    logh=np.ascontiguousarray(np.log2(np.maximum(1.e-19,h)),'f8')
    wt=np.ones(len(h),'f8');wt[:76]=weight
    used={};constraints=[]
    for j,pair in enumerate(e):
        for v in pair:
            if v in used:constraints.append((used[v],j))
            used[v]=j
    before,after=np.asarray(constraints).T
    groups=np.full(75,-1)
    for i,c in enumerate(spec):groups[5*c['start']:5*c['stop']]=i
    perm=np.ascontiguousarray(initial,'i4')
    inverse=perm.argsort()
    def cost(i,stride=3):
        ch=spec[i]
        width=5*(ch['stop']-ch['start']);kind=ch['mode']
        k={'omega':-1,'local':-2}[kind] if type(kind)==str else 30-kind
        return lib.price98(len(h),width,k,ch.get('first_k',k),logh.ctypes.data,perm[5*ch['start']:].ctypes.data,wt.ctypes.data,omega,local,exponent,stride)
    rng=np.random.default_rng(seed+cfg['seed'])
    for stage,(iters,stride,heat) in enumerate([(steps,3,.0075),(steps//3,1,.00023)]):
        prev=np.array([cost(i,stride) for i in range(len(spec))])
        first=now=prev.sum()
        best=(now,perm.copy())
        for temp,(a,b) in zip(np.geomspace(heat,.000001,iters),rng.integers(1,75,(iters,2))):
            if a==b or (groups[a]==groups[b] and (groups[a]==-1 or a%5==b%5)):continue
            i,j=perm[a],perm[b]
            inverse[i],inverse[j]=b,a
            if not np.any(inverse[before]>=inverse[after]):
                perm[a],perm[b]=j,i
                z=prev.copy()
                for g in set([groups[a],groups[b]])-{-1}:z[g]=cost(g,stride)
                total=z.sum()
                if total<now or rng.random()<np.exp((now-total)/max(1.e-25,temp*now)):
                    now=total;prev=z
                    if now<best[0]:best=(now,perm.copy())
                    continue
                perm[a],perm[b]=i,j
            inverse[i],inverse[j]=a,b
        print('soft-layout',stage,mode,first,best[0],best[0]/first,prev,flush=True)
        perm=best[1];inverse=perm.argsort()
    assert not np.any(inverse[before]>=inverse[after])
    assert np.array_equal(splitmass(e)[perm],splitmass(e[perm]))
    return perm

