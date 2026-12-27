# SPDX-License-Identifier: Apache-2.0
"""Independent source of all weight pairs with two regular orbits and distance >= 7."""
from tensor import *
from collections import Counter
def orbit(x):
    v=[x]
    while (y:=mul(v[-1],v[-1]))!=x:v.append(y)
    return v
def selector(w):
    # Trace is bit 11 in the polynomial basis used here.
    t=[sum((mul(1<<j,y)>>11)<<i for i,y in enumerate(w)) for j in range(12)]
    return t
def main():
    reps=[x for x in range(1,4096) if min(orbit(x))==x]
    normal=[];words={};duals={};bs={}
    for x in reps:
        q=orbit(x)
        if len(q)!=12:continue
        normal.append(x)
        p=selector(q)
        words[x]=[act(p,z).bit_count() for z in reps]
        if rank(p)==12:duals[x]=red(gauss((v,1<<i) for i,v in enumerate(p)),1)
        bs[x]=p
    assert len(normal)==335
    seeds=[];stats=Counter()
    for x,y in combinations(normal,2):
        if not all(i+j>=7 for i,j in zip(words[x],words[y])):continue
        a,b=(x,y) if x in duals else (y,x)
        mu=duals[a]
        assert act(bs[a],mu)==1
        h=act(bs[b],mu)
        h6=(h>>6)^(h&63)
        inv=act(bs[a],duals[b]) if b in duals else 0
        stats[h.bit_count(),h6.bit_count(),((inv>>6)^(inv&63)).bit_count()]+=1
        seeds.append((a,b,mu,h))
    print(len(seeds),stats)
    assert len(seeds)==128
    (ROOT/'search'/'regular.in').write_text(''.join('%d %d %d %d\n'%v for v in seeds))
if __name__=='__main__':main()
