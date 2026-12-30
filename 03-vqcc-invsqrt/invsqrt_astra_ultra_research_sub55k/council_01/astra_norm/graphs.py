# SPDX-License-Identifier: Apache-2.0
from match import *
from functools import lru_cache
def cycles(p):
    s=set(range(len(p)))
    while s:
        k=min(s);q=[k];s.remove(k)
        while (k:=p[k]) in s:q.append(k);s.remove(k)
        if len(q)>1:yield tuple(q)
@lru_cache(None)
def trees(c):
    # All reduced words modulo commuting disjoint edges. Each first
    # transposition splits its cycle. The two pieces are disjoint.
    h={}
    for i,j in itertools.combinations(range(len(c)),2):
        a,b=c[i],c[j]
        l,r=c[i:j],c[j:]+c[:i]
        for x,y in itertools.product(trees(l),trees(r)):
            # Swap a,b at the end. Remaining target maps ii -> (a,b) c[ii].
            v=x+y+(min(a,b)*16+max(a,b),)
            key=tuple(sorted(v))
            if key in h:
                for vertex in c:
                    assert tuple(e for e in v if vertex in divmod(e,16))==tuple(e for e in h[key] if vertex in divmod(e,16))
            h[key]=v
    if len(c)==1:return ((),)
    n=len(c)-1
    assert len(h)==math.comb(3*n,n)//(2*n+1)
    return tuple(h.values())
def graphs(p):
    for w in itertools.product(*(trees(q) for q in cycles(p))):
        v=sum(w,())
        f=list(range(len(p)))
        for e in v:
            a,b=divmod(e,16);f[a],f[b]=f[b],f[a]
        assert all(f[p[i]]==i for i in range(len(f)))
        yield v


