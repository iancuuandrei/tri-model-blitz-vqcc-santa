"""Memoized feasibility search on a reduced colored frontier, then replay on actual vertices."""
from common import *
import functools
def tail():
    # Three cycles of three reverse batches go from 76 to 61, 46 and 31 zero masks.
    # Two more flat batches leave 11 zeros and one pair per color.
    f=tuple(sorted([0]*11+[1<<j for j in range(5) for i in range(2)]))
    @functools.lru_cache(None)
    def dfs(s):
        if len(s)==1: return []
        j=(len(s)-2)%5
        choices=sorted({v for v in s if s.count(v)>1},key=lambda v:(-s.count(v^(1<<j))%100 if s.count(v^(1<<j)) else 100,-s.count(v),v))
        for v in choices:
            t=list(s);t.remove(v);t.remove(v);t.append(v^(1<<j))

            res=dfs(tuple(sorted(t)))
            if res is not None:return [v]+res
        return None
    t=dfs(f)
    print('tail',t,dfs.cache_info(),flush=True)
    return t
def pattern():
    t=tail()
    assert t is not None and len(t)==20
    return ([0]*10+[1<<i for i in range(4,-1,-1)])*3+[0]*10+t
def design(mass):
    seq=pattern()
    pool=[(mass[i],0,i) for i in range(N)]
    nodes=[]
    for a in range(74,-1,-1):
        need=seq[74-a] if a>=75-len(seq) else None
        cand=sorted(v for v in pool if need is None or v[1]==need)
        l,r=cand[:2];pool.remove(l);pool.remove(r)
        u,v=sorted([l[2],r[2]])
        nodes.append((u,v))
        pool.append((l[0]+r[0],(l[1]^(1<<(a%5))) if need is not None else -1,u))
    return np.array(nodes[::-1])
def test(edges):
    masks=[0]*76
    safe=[]
    for a in range(74,-1,-1):
        p,c=edges[a]
        ok=masks[p]==masks[c] and masks[p]>=0
        masks[p]=masks[p]^(1<<(a%5)) if ok else -1
        safe.append(ok)
    return np.array(safe[::-1])
if __name__=='__main__':
    e=design(np.ones(N)); print(test(e).reshape(15,5).sum(1));print(support(e).sum(0))

