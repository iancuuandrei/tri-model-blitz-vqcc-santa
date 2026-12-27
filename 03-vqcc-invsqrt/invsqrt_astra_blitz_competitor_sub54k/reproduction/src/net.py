# SPDX-License-Identifier: Apache-2.0
"""Partial truth synthesis by interpolation and quadratic decomposition."""
from core import *
from logic import factors,plain,evaluate
from prefix import compact,solve
from itertools import combinations
from functools import lru_cache

def form(cols,z,one,maxdeg):
    terms,vec=[],[]
    for k in range(maxdeg+1):
        for subset in combinations(range(len(cols)),k):
            x=one
            for i in subset:x&=cols[i]
            if x:terms.append(subset);vec.append(x)
        coeff=solve(vec,z)
        if coeff is not None:
            return [term for j,term in enumerate(terms) if coeff>>j&1]
    return None

def reduce_form(terms):
    # Shift common monomials into a temporary AND and re-solve.
    n=sum(1 for t in terms if len(t)>2)
    if n==0:return len(factors(terms)[1])
    return 3*n+sum(max(0,len(t)-3) for t in terms)

@lru_cache(None)
def synth(cols,z,one):
    ext=[]
    terms=form(cols,z,one,8)
    if len(cols)<=7 and max(map(len,terms), default=0)==3:
        from reduce_mc import firstprod
        alt=firstprod(cols,z,one)
        if alt:return alt
    while any(len(t)>2 for t in terms):
        allpairs=set(p for t in terms if len(t)>2 for p in combinations(t,2))
        def cand(p):
            x=cols[p[0]]&cols[p[1]]
            new=form(cols+(x,),z,one,max(map(len,terms)))
            return reduce_form(new),len(new),p,new
        score,length,p,new=min(map(cand,sorted(allpairs)))
        if reduce_form(new)>=reduce_form(terms):
            # Always advance by explicit substitution if a free-column ordering stalled.
            p=min(allpairs,key=lambda ij:-sum(set(ij)<=set(t) for t in terms))
            new=[tuple(sorted(set(t)-set(p)))+(len(cols),) if set(p)<=set(t) else t for t in terms]
        ext.append(p)
        cols=cols+(cols[p[0]]&cols[p[1]],)
        terms=new
        if len(ext)>20:raise ArithmeticError('Unfactored predicate')
    return ext,terms

def spec(features,target):
    r=compact([np.array(f,np.int64) for f in features],np.array(target,np.int64))
    if r is None:raise ArithmeticError('support collision')
    x,z,one=r
    return synth(tuple(x),z,one)

def terms_to_anf(p,n):
    x=[{(i,)} for i in range(n)]
    def mul(seq):
        r={()}
        for j in seq:
            t=set()
            for a in r:
                for b in x[j]:t.symmetric_difference_update([tuple(sorted(set(a+b)))])
            r=t
        return r
    for i,j in p[0]:
        if isinstance(i,tuple):
            x.append({tuple(sorted((a,b))) if a!=b else (a,) for a in i for b in j})
            for a in set(i)&set(j):
                for b in set(i)&set(j):
                    if a<b:x[-1].discard((a,b))
        else:x.append(mul((i,j)))
    r=set()
    for seq in p[1]:r.symmetric_difference_update(mul(seq))
    return sorted(r)

def dirty_poly(c,features,tgt,terms,dirty):
    """Split a shared product using g(t^p) XOR g(t), where g is affine in t."""
    simple=[t for t in terms if len(t)<=2]
    plain(c,tgt,features,simple)
    remaining=[t for t in terms if len(t)>2]
    while remaining:
        pairs=set(p for t in remaining for p in combinations(t,2))
        p=min(pairs,key=lambda q:(-sum(set(q)<=set(t) for t in remaining),q))
        group=[tuple(i for i in t if i not in p) for t in remaining if set(p)<=set(t)]
        remaining=[t for t in remaining if not set(p)<=set(t)]
        a,b=[features[i] for i in p]
        if c.free:
            w=c.and_compute(a,b)
            dirty_poly(c,features+[w],tgt,[t+(len(features),) for t in group],dirty)
            c.and_erase(a,b,w)
        else:
            assert dirty
            w=dirty[0]
            for _ in range(2):
                c.ccx(a,b,w)
                dirty_poly(c,features+[w],tgt,[t+(len(features),) for t in group],dirty[1:]+[a,b])

def emit(c,w,tgt,p,dirty=(),phase=None):
    if len(c.free)<len(p[0]):
        assert phase is None
        dirty_poly(c,w,tgt,terms_to_anf(p,len(w)),list(dirty))
        return
    q=w[:]
    for i,j in p[0]:
        if isinstance(i,tuple):
            w=c.alloc()[0]
            evaluate(c,q,i,j,lambda a,b:c.and_compute(a,b,w))
            q.append(w)
        else:q.append(c.and_compute(q[i],q[j]))
    plain(c,tgt,q,p[1],phase)
    for i,j in reversed(p[0]):
        w=q.pop()
        if isinstance(i,tuple):evaluate(c,q,i,j,lambda a,b:c.and_erase(a,b,w))
        else:c.and_erase(q[i],q[j],w)

def bits(v,n):
    return [(v>>i)&1 for i in range(n)]
def cost(p):
    return len(p[0])+len(factors(p[1])[1])

