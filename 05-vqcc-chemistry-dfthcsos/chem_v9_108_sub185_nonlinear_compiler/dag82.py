# SPDX-License-Identifier: Apache-2.0
"""Triangular synthesis over ANF coordinates. Each output-bearing node
reads earlier nodes and commits two coefficients to a different lane."""
from banks import *

def mul(u,v):
    # 16 low truths encoded by their high columns, pointwise AND
    return [x&y for x,y in zip(u,v)]
def add(*args):
    out=[0]*16
    for r in args:
        for i,v in enumerate(r):out[i]^=v
    return out
def pure(x,m,mask):
    return [x^(mask if l&m==m else 0) for l in range(16)]
def rank(v,mask):
    return len(Lin([(mask,0)]+[(x^v[0],0) for x in v[1:]]))-1
def commit(row,o,value,hi):
    a=anf(value)
    accumulate(hi,a[0],o)
    for i in range(1,16):row[i]^=a[i]

def chain(rows,indices,axes,mask):
    previous=[];result=[]
    for j,(a,b) in enumerate(axes):
        row,out=rows[indices[j]]
        prev=add(*previous)
        pa=anf(prev)
        # No earlier node contributes to the a or b pivot or a proper
        # nonconstant subset of b. a is not a subset of b either.
        assert not pa[a] and not any(pa[s] for s in range(1,16) if s&b==s) and a&b!=a
        x=row[a];y=row[b]^pa[0]
        h=mul(pure(x,b,mask),add(pure(y,a,mask),prev))
        assert anf(h)[a]==row[a] and anf(h)[b]==row[b]
        result.append((x,y,a,b,h,indices[j]))
        previous.append(h)
    return result

def dag82(delta,seed=108,greedy=True):
    e=Emit();b=Banks(e,(len(delta)+15)//16,seed)
    t=tensor(delta);g=factor(t,dense=True);high=[r[0] for r in t]
    w,stack=wires(e,ALL)
    # Try multiple triangular orderings. Score the actual residual support
    # after each complete speculative chain. Break ties by mixed rank.
    orders=[((3,5),(8,6),(1,2)),((6,10),(1,12),(2,4)),((5,12),(2,9),(4,1))]
    chosen=[];hist={};counts=[]
    for i in range(0,len(g)-2,3):
        opts=[]
        for axes in orders if greedy else orders[:1]:
            c=chain(g,[i,i+1,i+2],axes,(1<<b.H)-1)
            score=sum(sum(int(v!=l) for v,l in zip(anf(h)[1:],g[k][0][1:])) for x,y,a,z,h,k in c)
            opts.append(((score,-sum(rank(v[4],(1<<b.H)-1) for v in c)),c))
        _,c=min(opts,key=lambda x:x[0]);chosen.append(c)
        for x,y,a,z,h,k in c:
            r,o=g[k];commit(r,o,h,high)
            hist[rank(h,(1<<b.H)-1)]=hist.get(rank(h,(1<<b.H)-1),0)+1
            counts.append(o.bit_count())
    wants=[h for c in chosen for x,y,*_ in c for h in (x,y)]
    tailwants=[h for x,y,*_ in pairs(g) for h in (x,y)]
    b.fill(76,wants+tailwants)
    for c in chosen:
        need=wants[:6];wants=wants[6:]
        b.demand(need,wants+tailwants[:150],keep=3)
        cache=[];prior=0
        for x,y,a,z,h,k in c:
            U=b.S.solve(x)^w[z];V=b.S.solve(y)^w[a]^prior
            q=e.scratch(U,V,'dag_nodes')
            cache.append((q,U,V));prior^=1<<q
            e.lin(1<<q,g[k][1])
        close(e,cache)
    tail(b,g,high,w,stack)
    return e,dict(mixed_rank=len(g),chains=len(chosen),depth_in_mixed_nodes=3,
                  mixed_ranks=hist,fanout=counts,refills=b.misses)



