# SPDX-License-Identifier: Apache-2.0
"""Fit a scale classifier by fixing a nine-dimensional linear factor space.
Only linear equations on exact reachable addresses are solved in the fit.
"""
from short_end import *
import random
def small(j):
    cfg=json.loads((HERE/('body_select%d.json'%j)).read_text())
    u,v,k,y,r=data(cfg,slice(0,255))
    cols=[(w>>b)&1 for w,n in [(y,25),(v,2),(r,2)]for b in range(n)]
    n=len(cols)
    basis=[bits(x) for x in cols];rhs=bits(k>=8)
    rng=random.Random(995)
    best=None
    for z in range(6000):
        m=[rng.getrandbits(n)for _ in range(9 if z else 10)]
        L=[[i for i in range(n)if w>>i&1]for w in m]
        left=[]
        for block in L:
            b=0
            for i in block:b^=basis[i]
            left.append(b)
        s=solve([(1<<255)-1]+basis+[x&y for x in left for y in basis],rhs)
        if s is None:continue
        terms=set()
        if s&1:terms.add(())
        for i in range(n):
            if s>>(1+i)&1:terms.add((i,))
        for a,b in enumerate(L):
            for i in range(n):
                if s>>(1+n+n*a+i)&1:
                    for p in b:terms^={tuple(sorted({i,p}))}
        terms=sorted(terms);rank=len(factors(terms)[1])
        if best is None or rank<best['rank']:
            best=dict(rank=rank,trial=z,terms=terms)
            print(j,z,rank,flush=True)
            if rank<=9:break
    assert best is not None
    save('m6_%d/classifier.json'%j,best)
if __name__=='__main__':
    for j in (0,1):small(j)
