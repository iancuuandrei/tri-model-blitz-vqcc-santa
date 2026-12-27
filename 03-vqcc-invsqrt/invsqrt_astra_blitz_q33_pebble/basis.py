# SPDX-License-Identifier: Apache-2.0
"""Partial truth tables as quadratic observations along a reversible circuit.
Each stage changes just one variable. Its new quadratic observations can
all be accumulated by one product and affine gates. The inverse walks the
same changes in reverse order. No hidden oracle table is consulted.
"""
import random,itertools
from functools import lru_cache
from logic import plain,factors,evaluate
from core import ONE

@lru_cache(None)
def fit(tab,clean,trials=3):
    n=len(tab).bit_length()-1
    ids=[i for i,y in enumerate(tab) if y!=-1]
    one=(1<<len(ids))-1
    X=[sum(((i>>j)&1)<<k for k,i in enumerate(ids)) for j in range(n)]
    target=sum(tab[i]<<k for k,i in enumerate(ids))
    rng=random.Random(67+n*57+clean)
    best=None
    for _ in range(trials):
        basis={}
        cols=[]
        result=target
        mask=0
        def put(v,key):
            r=1<<len(cols)
            while v:
                b=v.bit_length()-1
                if b not in basis:
                    cols.append(key)
                    basis[b]=(v,r)
                    return True
                w,k=basis[b]
                v^=w;r^=k
            return False
        def reduce():
            nonlocal mask,result
            while result:
                v=result.bit_length()-1
                if v not in basis:return
                a,m=basis[v];result^=a;mask^=m
        A=X[:]
        put(one,(-1,()))
        for i in range(n):put(A[i],(-1,(i,)))
        for i,j in itertools.combinations(range(n),2):put(A[i]&A[j],(-1,(i,j)))
        reduce()
        steps=[]
        fails=0
        while result and fails<50:
            fresh=len(A)<n+clean
            t=len(A) if fresh else rng.randrange(len(A))
            pool=[i for i in range(len(A)) if i!=t]
            rng.shuffle(pool)
            i=[pool[0]]+[v for v in pool[2:] if rng.getrandbits(1)]
            j=[pool[1]]+[v for v in pool[2:] if rng.getrandbits(1)]
            a=b=0
            for v in i:a^=A[v]
            for v in j:b^=A[v]
            u=(0 if fresh else A[t])^(a&b)
            count=len(cols)
            k=len(steps)
            put(u,(k,()))
            for h,y in enumerate(A):
                if h!=t:put(u&y,(k,(h,)))
            if len(cols)==count:
                fails+=1;continue
            fails=0
            steps.append((i,j,t,fresh))
            if fresh:A.append(u)
            else:A[t]=u
            reduce()
        if result:continue
        groups=[[] for i in range(len(steps)+1)]
        for idx,(layer,term) in enumerate(cols):
            if mask>>idx&1:groups[layer+1].append(term)
        base=groups[0]
        used=[(s,term) for s,term in zip(steps,groups[1:])]
        while used and not used[-1][1]:used.pop()
        cost=len(factors(base)[1])+sum(2-int(s[3])+int(any(t)) for s,t in used)
        item=(cost,base,used)
        if best is None or cost<best[0]:best=item
    return best

def emit(c,w,inputs,plan):
    _,base,steps=plan
    plain(c,w,inputs,base)
    x=list(inputs)
    for (a,b,t,fresh),terms in steps:
        if fresh:
            assert t==len(x)
            x.extend(c.alloc())
        evaluate(c,x,a,b,lambda y,z:(c.and_compute if fresh else c.ccx)(y,z,x[t]))
        if () in terms:c.cx(x[t],w)
        linear=[x[j[0]] for j in terms if j]
        if linear:
            pivot=linear[0]
            c.xor(pivot,*linear[1:])
            c.ccx(x[t],pivot,w)
            c.xor(pivot,*linear[1:])
    for (a,b,t,fresh),_ in reversed(steps):
        if fresh:
            assert t==len(x)-1
            evaluate(c,x,a,b,lambda y,z:c.and_erase(y,z,x[t]))
            x.pop()
        else:evaluate(c,x,a,b,lambda y,z:c.ccx(y,z,x[t]))

