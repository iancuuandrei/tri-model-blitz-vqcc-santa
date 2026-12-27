# SPDX-License-Identifier: Apache-2.0
"""GF(64) reciprocal, restricted two-block in-place search; Python ints are 64-lane functions."""
import itertools, json, collections
from pathlib import Path
from rank_search import mul,span
def word(f):
    return [sum((f(z)>>j&1)<<z for z in range(64)) for j in range(3)]
def xorall(v):
    w=[0]
    for x in v:w += [a^x for a in w]
    return w
def test():
    A=word(lambda z:z&7);B=word(lambda z:z>>3)
    def reciprocal(z):
        a,b=z%8,z//8
        n=mul(a,a)^mul(a,b)^mul(b,b)
        return 0 if not n else next(i for i in range(1,8) if mul(i,n)==1)
    W=word(reciprocal)
    U=word(lambda z:mul(z%8,reciprocal(z)))
    V=word(lambda z:mul(z//8,reciprocal(z)))
    raw=[xorall(A)[m]&xorall(B)[m] for m in (1,2,4,3,5,6)]
    data={}
    for name,F,T,other in [('part1',A+B+W,U,raw),('part2',U+B+W,V,[]),('joint',A+B+W,U+V,raw),('part2_with_U_pairs',U+B+W,V,[u&v for u,v in itertools.combinations(U,2)])]:
        free=span(F+other)
        target=span(F+other+T)
        def elim(s):
            ix=sorted(s.items(),reverse=True)
            return lambda x:reduce1(ix,x)
        mod=elim(free); mod2=elim(target)
        f=xorall(F);coll=collections.defaultdict(set)
        for j in range(1,len(f)):
            for k in range(j+1,len(f)):
                # Quotient by invertible 2x2 mixing on the two forms.
                if (k^j)<k:continue
                h=f[j]&f[k];v=mod(h)
                if v:coll[mod2(v)].add(v)
        dim=len(target)-len(free)
        assert dim==len(T) and 0 not in coll and max(map(len,coll.values()))==1
        lower=next(t for t in range(dim,2*dim+4) if (1<<(t-dim))-1>=t)
        data[name]=dict(free_rank=len(free),target_increment=dim,cosets=len(coll),max_size=1,lower_bound=lower)
    return data
def reduce1(rows,v):
    for k,j in rows:
        if v>>k&1:v^=j
    return v
if __name__=='__main__':
    data=test()
    assert data['part1']['lower_bound']==data['part2']['lower_bound']==6
    assert data['joint']['lower_bound']==10
    print(data)
    Path('leaf_bounds.json').write_text(json.dumps(data,indent=2))