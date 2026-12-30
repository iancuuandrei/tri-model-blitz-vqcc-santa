# SPDX-License-Identifier: Apache-2.0
"""Algebraic gate compiler for the short curved transfer and sign repair.
Split the algebraic normal form into common factors. A clean factor costs
one product and closes by measurement. Minimize each quadratic via its
alternating matrix, including forms on partially specified addresses.
"""
from synth import *
from logic import factors,evaluate

def affine_mask(mask):
    return [i for i in range(mask.bit_length()) if (mask>>i)&1]

@lru_cache(None)
def terms(n):
    return sorted(range(1<<n),key=lambda k:(k.bit_count(),k))
def interpolate(tab,n,order=None):
    idx=np.flatnonzero(tab>=0)
    if len(idx)==1<<n:
        v=tab.copy()
        for i in range(n):
            pair=v.reshape(-1,2,1<<i)
            pair[:,1]^=pair[:,0]
        return tuple(np.flatnonzero(v).tolist())
    items=terms(n) if order is None else order
    vec=[pack((idx>>j)&1)for j in range(n)]
    base={};rows={0:(1<<len(idx))-1}
    sol=pack(tab[idx]);coeff=0
    for m in items:
        if not sol:break
        if not m:a=rows[0]
        else:
            p=m&(m-1)
            rows[m]=a=rows[p]&vec[(m^p).bit_length()-1]
        k=1<<m
        while a:
            r=a.bit_length()-1
            if r not in base:base[r]=a,k;break
            x,y=base[r];a^=x;k^=y
        while sol and (r:=sol.bit_length()-1) in base:
            x,y=base[r];sol^=x;coeff^=y
    assert not sol
    return tuple(affine_mask(coeff))

def linear(q):
    return sum(1<<j for j in q)
@lru_cache(None)
def decompose(poly):
    node=[];pending=[]
    for mask in poly:
        if mask.bit_count()>2:pending.append(mask)
        else:node.append(tuple(affine_mask(mask)))
    lin,pairs=factors(node)
    return int(-1 in lin),linear([i for i in lin if i>=0]),tuple((linear(a),linear(b))for a,b in pairs),tuple(pending)

def cubic_blocks(poly):
    # Gather high-degree products into shared prefix subexpressions.
    groups=[];poly=set(poly)
    while poly:
        scores={}
        for m in poly:
            for a,b in combinations(affine_mask(m),2):
                k=(1<<a)|(1<<b)
                scores[k]=scores.get(k,0)+1
        shared=max(scores,key=lambda k:(scores[k],k))
        hit=[m for m in poly if m&shared==shared]
        poly.difference_update(hit)
        groups.append((shared,tuple(m^shared for m in hit)))
    return groups

def xor_form(c,x,t,linear,one=0):
    if one:c.x(t)
    for i in affine_mask(linear):c.cx(x[i],t)
def emit_poly(c,x,t,poly,dirty):
    one,lin,pairs,high=decompose(tuple(sorted(poly)))
    xor_form(c,x,t,lin,one)
    for a,b in pairs:
        evaluate(c,x,affine_mask(a),affine_mask(b),lambda i,j:c.ccx(i,j,t))
    if not high:return
    if c.free:
        sub=[]
        for mask,children in cubic_blocks(high):
            a,b=[x[i]for i in affine_mask(mask)]
            w=c.and_compute(a,b)
            emit_poly(c,x+[w],t,[m|(1<<len(x)) for m in children],dirty)
            c.and_erase(a,b,w)
    else:
        # Products differing by a linear tail share one ladder.
        todo=set(high)
        while todo:
            scores={}
            for m in todo:
                for i in affine_mask(m):
                    k=m^(1<<i)
                    scores[k]=scores.get(k,0)+1
            stem=max(scores,key=lambda k:(scores[k],-k.bit_count()))
            hit=[m for m in todo if m&stem==stem and (m^stem).bit_count()==1]
            todo.difference_update(hit)
            vs=[x[(m^stem).bit_length()-1]for m in hit]
            for w in vs[1:]:c.cx(w,vs[0])
            mcx(c,[x[i]for i in affine_mask(stem)]+vs[:1],t,dirty)
            for w in vs[1:]:c.cx(w,vs[0])

def bit(c,x,t,tab,dirty,priority=()):
    if len(x)>10:
        return threshold(c,x,t,tab,dirty)
    pol=interpolate(tab,len(x))
    emit_poly(c,x,t,pol,dirty)

def threshold(c,x,t,tab,dirty):
    # For each eight-bit coarse key, the remaining data are monotone.
    # Split only where both outputs occur and pull out an affine tail.
    rows=tab.reshape(256,-1)
    n=len(x)-8
    word=x[:n]
    top=x[n:]
    cols=np.arange(1<<n)
    coeff=np.zeros(256,np.int32)-1
    # Cover the boundary cells with dyadic intervals, merge consecutive
    # keys sharing the same comparison, then emit the common subexpressions.
    branches={}
    for j,row in enumerate(rows):
        bits=np.flatnonzero(row>=0)
        if not len(bits):continue
        y=row[bits];coeff[j]=y[0]
        cut=np.flatnonzero(y[1:]!=y[:-1])
        assert len(cut)<=1
        if not len(cut):continue
        lo=int(bits[cut[0]])+1;hi=int(bits[cut[0]+1])
        edge=max(range(lo,hi+1),key=lambda x:x&-x)
        branches[j]=(edge,lo,hi)
    # Construct an ordered tree of input predicates. Shared high selectors
    # are represented by a conjunction of zero or more temporary wires.
    bit(c,top,t,coeff,dirty)
    def visit(items,remaining,ctrl):
        if not items:return
        if not remaining:
            assert len(items)==1
            boundary=branches[items[0]][0]
            compare(c,word,t,boundary,ctrl,dirty+top)
            return
        i=max(remaining,key=lambda j:abs(sum((z>>j)&1 for z in items)*2-len(items)))
        rest=[k for k in remaining if k!=i]
        a=[z for z in items if not z>>i&1]
        b=[z for z in items if z>>i&1]
        if ctrl and c.free:
            w=c.and_compute(ctrl[0],top[i])
            visit(b,rest,[w]);c.cx(ctrl[0],w)
            visit(a,rest,[w]);c.cx(ctrl[0],w)
            c.and_erase(ctrl[0],top[i],w)
        else:
            visit(b,rest,ctrl+[top[i]])
            c.x(top[i]);visit(a,rest,ctrl+[top[i]]);c.x(top[i])
    visit(list(branches),list(range(8)),[])
def compare(c,x,t,boundary,ctrl,aux):
    # x >= boundary as a disjoint sum of dyadic prefixes.
    m=boundary
    while m<1<<len(x):
        low=m&-m
        first=low.bit_length()-1
        flip=[x[j]for j in range(first,len(x))if not(m>>j)&1]
        c.flip(flip);mcx(c,ctrl+x[first:],t,aux)
        c.flip(flip);m+=low

