# SPDX-License-Identifier: Apache-2.0
"""Search a shared quadratic auxiliary by reducing columns modulo the quadratic space."""
from itertools import combinations
from functools import lru_cache

def span(x,f):
    basis={}
    for i,w in enumerate(x):
        m=1<<i
        while w:
            p=w.bit_length()-1
            if p not in basis:basis[p]=(w,m);break
            a,b=basis[p];w^=a;m^=b
    return basis
def reduce(basis,w):
    d=0;r=0
    while w:
        p=w.bit_length()-1
        if p not in basis:
            r|=1<<p;w^=1<<p
        else:
            a,b=basis[p];w^=a;d^=b
    return r,d

def firstprod(x,y,one):
    from logic import factors
    n=len(x)
    pairs=list(combinations(range(n),2))
    names=[()]+[(i,) for i in range(n)]+pairs
    basis=span([one]+list(x)+[x[i]&x[j] for i,j in pairs],None)
    r,_=reduce(basis,y)
    if not r:return
    q=[tuple(reduce(basis,v&(x[i]&x[j]))[0] for v in x) for i,j in pairs]
    masks=[(0,())]
    for i,w in enumerate(x):masks.extend([(u^w,t+(i,)) for u,t in masks])
    best=None
    for a in range(1,1<<n):
        for b in range(1,a):
            if a^b<=a:continue
            u,t=masks[a];v,s=masks[b];aux=u&v
            A=B=0
            rest=[]
            for w in x:
                g=reduce(basis,aux&w)[0]
                rest.append(g);A|=g
            if r&~A:continue
            rem,coeff=reduce(span(rest,None),r)
            if rem:continue
            left=y
            for i,z in enumerate(x):
                if coeff>>i&1:left^=aux&z
            l,p=reduce(basis,left)
            if l:continue
            for add in (0,1):
                _,p=reduce(basis,left^(aux if add else 0))
                terms=[term for i,term in enumerate(names) if p>>i&1]
                terms.extend((i,n) for i in range(n) if coeff>>i&1)
                if add:terms.append((n,))
                size=len(factors(terms)[1])
                z=size,len(terms),t,s,terms
                if best is None or z<best:best=z
            if best[0]<=2:return [(best[2],best[3])],best[4]
    if best:return [(best[2],best[3])],best[4]

