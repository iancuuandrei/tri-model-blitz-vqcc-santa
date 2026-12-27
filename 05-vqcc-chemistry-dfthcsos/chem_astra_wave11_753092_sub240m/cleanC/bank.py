# SPDX-License-Identifier: Apache-2.0
"""Streaming high-bank synthesis with a protected quadratic suffix.
Adapted from #28 support38.py. No stored subspace or table."""
from linear import *
from itertools import combinations
from functools import lru_cache

@lru_cache(None)
def kernel_cut():
    fn=CDLL(str(Path('cuts.dll').resolve())).steer
    fn.argtypes=[c_int,c_int,c_int,POINTER(c_uint64),POINTER(c_uint64),c_uint64,c_int,POINTER(c_uint64)]
    return fn
def packed(L):
    return (c_uint64*(len(L)*3))(*(m for x in L for m in (x&((1<<64)-1),(x>>64)&((1<<64)-1),x>>128)))
def steer(H,W,Z,rng,budget):
    out=(c_uint64*4)()
    steps=kernel_cut()(H,len(W),len(Z),packed(W),packed(Z),rng.getrandbits(63),budget,out)
    if steps<0:
        if steps!=-1:raise RuntimeError(('bad steer',steps,H,len(W),len(Z)))
        return None
    a=out[0]|(out[1]<<63);b=out[2]|(out[3]<<64)
    x,y=mul(a,W),mul(b,W)
    assert solve(span(W),x&y) is None and solve(span(W+Z),x&y) is not None
    return (x,y,steps)
def choose_phi(H,fut,free,domain):
    S=span(free);T=span(H)
    for x in fut:
        if len(T)==len(S)+1 and solve(T,x) is not None:
            if solve(S,x) is None:continue
        else:
            add(S,x,0);add(T,x,0)
        if len(S)==domain-1:break
    for x in H:
        while x and x.bit_length()-1 in S:x^=S[x.bit_length()-1][0]
        if x:
            m=x.bit_length()-1
            phi=1<<m
            for j in sorted(S):
                if j>m and (S[j][0]&phi).bit_count()%2:phi^=1<<j
            return phi
    raise ValueError('releasing a live direction')
def extend(S,terms,live,i,domain):
    add(S,live[i],1<<len(terms));terms.append((i,))
    for j in live:
        if i==128 or j==128 or i==j:continue
        if len(S)==domain:break
        add(S,live[i]&live[j],1<<len(terms));terms.append((j,i))
def measure(q,t,H):
    v=q.pop(t);S={};terms=[]
    for i,x in q.items():add(S,x,1<<len(terms));terms.append((i,))
    for j,k in combinations([a for a in q if a!=128],2):
        add(S,q[j]&q[k],1<<len(terms));terms.append((j,k))
        if len(S)==H:break
    fix=solve(S,v)
    assert fix is not None
    return ('M',t,[terms[i] for i in bits(fix)])
def terminal(base,cache,H):
    # Change the high basis by CNOTs until every pivot can be measured
    # with a phase repair in lower live quadratics.
    live=base.copy();q=cache.copy();pending=[i for i in q if i not in base]
    S={}; terms=[];fix=[];events=[]
    for i in live:extend(S,terms,live,i,H)
    shift=8192
    while pending:
        R=S.copy()
        for i in pending:
            w=add(R,q[i],1<<(shift+i))
            if w is not None:break
        else:return None
        cx=(w>>shift)^(1<<i)
        for j in bits(cx):
            q[i]^=q[j];events.append(('C',j,i))
        live[i]=q[i];pending.remove(i)
        m=w&((1<<shift)-1)
        fix.append(('M',i,[terms[j] for j in bits(m)]))
        extend(S,terms,live,i,H)
    return events+fix[::-1]
def lookup(q):
    S={}
    for i,x in q.items():assert add(S,x,1<<i) is None
    return S
