"""Positive and negative Davio expansions on a partial multiple-output truth table."""
import random
from functools import lru_cache

def affine(rows,n):
    base={}
    for t,out in rows:
        a,b=t|(1<<n),out
        while a:
            j=a.bit_length()-1
            if j not in base:base[j]=(a,b);break
            c,d=base[j];a^=c;b^=d
        if not a and b:return None
    sol={}
    for j in sorted(base):
        a,b=base[j];a^=1<<j
        while a:
            l=a&-a;b^=sol.get(l.bit_length()-1,0);a^=l
        if b:sol[j]=b
    return sol
def cost_leaf(f,n,d):
    if not d:return 0
    masks=set(f.values());const=f.get(n,0)
    return sum((0 if val==const and list(f.values()).count(val)==1 else 1) for val in masks)
def tree(x,y,n):
    rows=tuple(sorted(zip(map(int,x),map(int,y))))
    ordering=list(range(n));rng=random.Random(127)
    best=None
    for it in range(6):
        if it==1:ordering.reverse()
        elif it>=2:rng.shuffle(ordering)
        @lru_cache(maxsize=8192)
        def rec(data,idx,d):
            f=affine(data,n)
            if f is not None:
                return cost_leaf(f,n,d),('leaf',f)
            j=ordering[idx];b=1<<j
            t0={a:r for a,r in data if not (a&b)}
            t1={a^b:r for a,r in data if a&b}
            if not t0 or not t1:
                return rec(tuple((t0 or t1).items()),idx+1,d)
            common=tuple(sorted((a,t0[a]^t1[a]) for a in t0.keys()&t1.keys()))
            opts=[]
            if not common or not any(y for a,y in common):
                return rec(tuple(sorted((t0|t1).items())),idx+1,d)
            choices=[(0,t1|t0),(1,t0|t1)]
            if n-idx>5:
                choices=[min(choices,key=lambda p: sum(bool(b) for b in p[1].values()))]
            for inv,base in choices:
                # The selected-only rows use their own value as the extension
                # of the other cofactor and therefore need a zero difference.
                active=t0 if inv else t1
                dc=tuple(sorted((a,value^base[a]) for a,value in active.items()))
                cd,td=rec(dc,idx+1,d+1)
                ca,ta=rec(tuple(sorted(base.items())),idx+1,d)
                cost=ca+cd+(int(d>0)+max(0,d-3)*2)
                opts.append((cost,('xor',j,inv,ta,td)))
            if n-idx<=5:
                c0,u=rec(tuple(sorted(t0.items())),idx+1,d+1)
                c1,v=rec(tuple(sorted(t1.items())),idx+1,d+1)
                opts.append((c0+c1+int(d>0)+max(0,d-3)*2,(j,u,v)))
            return min(opts,key=lambda z:z[0])
        sol=rec(rows,0,0)
        if best is None or sol[0]<best[0]:best=sol
        rec.cache_clear()
    return best[1]
