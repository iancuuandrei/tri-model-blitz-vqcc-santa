# SPDX-License-Identifier: Apache-2.0
"""Direct symmetric slice quotient of the 12-bit DQI multiplication.
Track circuits of lifted columns, not just pairs of input basis points."""
from archive36 import *
from itertools import combinations
def symmetric(m,n=12):
    return sum((m>>j&1)*(m&((1<<(j+1))-1))<<(j*(j+1)//2) for j in range(n))
def reduce_by(d,x):
    tag=0
    for i in sorted(d,reverse=True):
        if (x>>i)&1:
            y,u=d[i];x^=y;tag^=u
    return x,tag
def matrix(xs):
    d={}
    for i,x in enumerate(xs):
        a,b=reduce_by(d,x)
        if a:d[a.bit_length()-1]=a,b^(1<<i)
    return d
def xsum(terms):
    q=0
    for t in terms:q^=t
    return q
def target():
    S=[sum((mul(1<<j,1<<i)>>k&1)<<(j*(j+1)//2+i) for j in range(12) for i in range(j+1)) for k in range(12)]
    return S
def setup():
    g=raw()[4]
    xs=[u for u,v,w in g];terms=[symmetric(u) for u in xs]
    d=matrix(terms);assert len(d)==len(set(xs))==42
    S=target();p=[reduce_by(d,q) for q in S];assert all(not x for x,y in p)
    W=[v for u,w,v in g]
    c=[sum((v>>j&1)<<i for i,v in enumerate(W)) for j in range(12)]
    assert c==[y for x,y in p]
    groups=defaultdict(list)
    for i in range(1,4096):
        r,w=reduce_by(d,symmetric(i));groups[r].append((i,w))
    return xs,W,groups
if __name__=='__main__':
    xs,W,g=setup();print('VERIFIED',len(g[0]),len(g),Counter(len(q) for q in g.values()),len(set(W)),Counter(W).most_common(8))
    print('VERIFIED extra',[a for a in g[0] if a[0] not in xs][:6])
    print('VERIFIED first coincident',next(((k,v[:5]) for k,v in g.items() if k and len(v)>1),None))
