"""Counting irredundant syntax. No claim of optimality for a supplied target set."""
from math import comb,log2
from functools import lru_cache

@lru_cache(None)
def kernel(s,n,j):
    return comb(2*(s+n-j)**2+1-(n-j),j)

@lru_cache(None)
def unrooted(s,n):
    if n==0: return 1
    return sum((1 if j&1 else -1)*kernel(s,n,j)*unrooted(s,n-j) for j in range(1,n+1))

@lru_cache(None)
def rooted(s,n,m):
    if n<m:return 0
    return sum((-1 if j&1 else 1)*comb(n-j,m)*kernel(s,n,j)*unrooted(s,n-j) for j in range(n-m+1))

@lru_cache(None)
def at_most(s,n,m):
    if n<m:return 0
    return rooted(s,n,m)+at_most(s,n-1,m)

def syntax_threshold(s,m,range_size,tail=0):
    # smallest n for which the union bound no longer gives a probability strictly below 2^-tail
    den=comb(range_size,m); n=m
    while at_most(s,n,m)*(1<<tail)<den: n+=1
    return n

def heuristic(p):
    t=p.targets;s=len(p.starts);m=len(t)
    h=log2(comb(max(t)-min(t)+1,m))
    n=0;z=0
    while z<h:
        z+=log2(1.5*min(p.k,s+n)**2);n+=1
    return n,h

if __name__=='__main__':
    from core import *
    p=load();a=programs();q=rows(PRIORITY)
    tab=[]
    for i,r in q.items():
        z=p[i]; b,h=heuristic(z); assert b==int(r['LB48'])
        s=len(z.starts); m=len(z.targets); span=z.targets[-1]-z.targets[0]+1
        assert min(z.targets)>max(z.starts)
        c=syntax_threshold(s,m,span)
        c20=syntax_threshold(s,m,span,20)
        R=(29*b)//20
        tab.append(dict(id=i,bin=z.bin,s=s,m=m,ref=len(a[i]),lb48=b,H=h,rho145_budget=R,syntax=c,syntax20=c20,surplus145=log2(at_most(s,R,m))-h,unrooted_bits=log2(unrooted(s,R))))
    table('results/syntax.csv',tab)
    for sz in [20,30,40,50,60,0]:
        g=[r for r in tab if r['bin']==sz or not sz]
        print(sz,len(g),[sum(x[y] for x in g) for y in ('ref','lb48','rho145_budget','syntax','syntax20')],round(sum(x['surplus145'] for x in g)/len(g),2))
    print('cohort')
    for r in tab:
        if r['id'] in IDS:print(r)
