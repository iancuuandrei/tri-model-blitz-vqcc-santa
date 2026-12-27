# SPDX-License-Identifier: Apache-2.0
"""Search quadratic interpolation column orders and select by binary rank."""
from core import *
from rare import cols
from logic import factors
from prefix import compact,solve
from itertools import combinations
import json

def pick(inputs,goal,perm):
    p=[inputs[j] for j in perm]
    xx,y,one=compact(p,goal)
    keys=[()]+[(i,) for i in perm]+list(combinations(perm,2))
    ans=solve([one]+xx+[v&w for v,w in combinations(xx,2)],y)
    if ans is None:return None
    return [[],[sorted(t) for i,t in enumerate(keys) if ans>>i&1]]

def search(name,inputs,goal,count):
    rng=np.random.default_rng(16)
    best=(99,9999)
    for i in range(-1,count):
        perm=list(range(len(inputs))) if i<0 else rng.permutation(len(inputs)).tolist()
        u=pick(inputs,goal,perm)
        if u is None:continue
        L,P=factors(u[1])
        price=len(P),len(L)+sum(len(a)+len(b) for a,b in P)
        if price<best:
            if price[0]<best[0]:print(name,i,price,flush=True)
            best=price;out=perm
            if price[0]<=8: break
    return out
