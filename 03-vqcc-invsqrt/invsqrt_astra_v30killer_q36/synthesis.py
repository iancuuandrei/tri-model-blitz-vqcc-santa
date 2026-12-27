# SPDX-License-Identifier: Apache-2.0
"""Search a nested affine selector chart, including the output quadratics."""
import itertools,random,json
from prefix import compact,solve
from logic import factors,plain,evaluate
from core import *
from digit_search import work,patterns
from functools import lru_cache

def products(w):
    return [()] + [(i,) for i in range(len(w))] + list(itertools.combinations(range(len(w)),2))
def allxor(w):
    out=[0]
    for v in w:out += [t^v for t in out]
    return out
def bits(k):return [i for i in range(k.bit_length()) if k>>i&1]
def mat(w,one):return [one]+w+[a&b for a,b in itertools.combinations(w,2)]
def chart(xx,y):
    w,z,one=compact(xx,y)
    return list(w),z,one
def quad_cost(q):return len(factors(q)[1])
def tree(problem,depth=3):
    w,z,one=problem
    ss=allxor(w)
    cols=mat(w,one);terms=products(w)
    @lru_cache(None)
    def quad(mask):
        sol=solve([mask&a for a in cols],z&mask)
        if sol is not None:return [terms[j] for j in bits(sol)]
    @lru_cache(None)
    def search(mask,d):
        q=quad(mask)
        if q is not None:return (quad_cost(q),[],[q])
        if d==0:return
        best=None
        seen={mask,0}
        for j in range(1,len(ss)):
            keep=mask&ss[j]
            if keep in seen:continue
            for inv,m in enumerate((keep,mask^keep)):
                seen.add(m)
                q=quad(mask^m)
                if q is None:continue
                more=search(m,d-1)
                if more is None:continue
                cost=quad_cost(q)+1+more[0]
                if not best or cost<best[0]:best=(cost,[(bits(j),inv)]+more[1],[q]+more[2])
        return best
    # In a selected interval, a deeper polynomial must correct for
    # the parent quadratic. Convert disjoint pieces by telescoping.
    best=search(one,depth)
    if not best:return
    cost,S,Q=best
    for i in reversed(range(1,len(Q))):Q[i]=sorted(set(Q[i])^set(Q[i-1]))
    return dict(cost=sum(map(quad_cost,Q))+len(S),select=S,forms=Q)
def run():
    s=patterns()
    for name,ns,y,budget,zero,start in work():
        if name in ['16','15','14','y7']:continue
        if name=='v3':continue
        pr=chart([s[o] for o in ns],y)
        r=tree(pr,2)
        print(name,r,flush=True)
        if r: (ROOT/'tmp'/(name+'_tree.json')).write_text(json.dumps(r))
if __name__=='__main__':run()

