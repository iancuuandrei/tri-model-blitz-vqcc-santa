# SPDX-License-Identifier: Apache-2.0
"""Truth-table to reversible XOR sum with free polarity and shared conjunctions.
Only active rows are constrained. Multi-output forms share forest subproducts.
The base operations include the inverse of borrowed (dirty) lines."""
import itertools,random
from functools import lru_cache
from collections import Counter
def binary(rows,n,order):
    basis={}
    for i,m in enumerate(order):
        a=sum((x&m==m)<<r for r,(x,y) in enumerate(rows));t=1<<i
        while a:
            j=a.bit_length()
            if j not in basis:basis[j]=a,t;break
            v,w=basis[j];a^=v;t^=w
        if len(basis)==len(rows):break
    z={}
    for k in range(max(y for x,y in rows).bit_length()):
        a=sum(((y>>k)&1)<<i for i,(x,y) in enumerate(rows));m=0
        while a:
            v,w=basis[a.bit_length()];a^=v;m^=w
        while m:
            p=m&-m;m^=p
            h=order[p.bit_length()-1];z[h]=z.get(h,0)^(1<<k)
    return z
def cnot(c,outs,t):
    for j in range(len(outs)):
        if t>>j&1:c.cx(outs[j],outs[(t&-t).bit_length()-1])
def mc(c,terms,out,dirty):
    if not terms:c.x(out);return
    if len(terms)==1:c.cx(terms[0],out);return
    if len(terms)==2:c.ccx(*terms,out);return
    if len(c.free):
        t=c.and_compute(terms[0],terms[1]);mc(c,[t]+terms[2:],out,dirty)
        c.and_erase(terms[0],terms[1],t);return
    # Double ladder on dirty borrowed data. The initial unknown prefix
    # contributes identically to both high toggles and cancels.
    n=len(terms)
    assert len(dirty)>=n-2 and not set(dirty)&set(terms+[out])
    a,b=terms[:2]
    for phase in (True,False):
        if phase:c.ccx(a,b,dirty[0])
        for j in range(2,n-1):c.ccx(terms[j],dirty[j-2],dirty[j-1])
        c.ccx(terms[-1],dirty[n-3],out)
        for j in range(n-2,1,-1):c.ccx(terms[j],dirty[j-2],dirty[j-1])
        if phase:c.ccx(a,b,dirty[0])
def share(net,xs,capacity):
    counts=Counter(p for t,v in net if len(t)>=3 for p in itertools.combinations(t,2))
    if not counts or capacity<=0:
        return ('leaf',net),sum(0 if len(t)<2 else (1 if len(t)==2 else 4*(len(t)-2)) for t,v in net)
    a,b=max(counts,key=lambda x:(counts[x],x))
    inside=[];outside=[]
    for t,v in net:
        if a in t and b in t:inside.append((tuple(j for j in t if j!=a and j!=b)+(xs,),v))
        else:outside.append((t,v))
    l,u=share(inside,xs+1,capacity-1);r,v=share(outside,xs,capacity)
    return ('pair',a,b,l,r),u+v+1
@lru_cache(None)
def plan(rows,n,capacity,trials):
    rng=random.Random(2775);best=10**9
    for i in range(trials):
        flip=i%(1<<n) if i<1<<n else rng.randrange(1<<n)
        Z=[(x^flip,y) for x,y in rows]
        m=list(range(1<<n))
        if i>=1<<n:rng.shuffle(m)
        m.sort(key=int.bit_count)
        q=binary(Z,n,m)
        net=[(tuple(j for j in range(n)if w>>j&1),v)for w,v in q.items()if v]
        shape,cost=share(net,n,capacity)
        if cost<best:best=cost;goal=flip,shape
    return goal
def emit(c,bits,targets,rowmap,dirty,trials=96):
    nm=len(bits)
    assert not set(bits)&set(targets) and not set(bits+targets)&set(dirty)
    flip,tree=plan(tuple(sorted(rowmap.items())),nm,len(c.free),trials)
    def orient():
        for j,w in enumerate(bits):
            if flip>>j&1:c.x(w)
    def walk(L,seq):
        if L[0]=='pair':
            _,a,b,l,r=L
            h=c.and_compute(seq[a],seq[b]);walk(l,seq+[h]);c.and_erase(seq[a],seq[b],h);walk(r,seq)
        else:
            for t,v in L[1]:
                dest=[w for j,w in enumerate(targets) if v>>j&1]
                for w in dest[1:]:c.cx(dest[0],w)
                mc(c,[seq[j] for j in t],dest[0],dirty)
                for w in dest[1:]:c.cx(dest[0],w)
    orient();walk(tree,bits);orient()
