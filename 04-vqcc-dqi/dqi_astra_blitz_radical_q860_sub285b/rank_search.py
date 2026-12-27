# SPDX-License-Identifier: Apache-2.0
"""Count distinct decomposable products modulo pure scalar corrections."""
from collections import Counter,defaultdict
import itertools,json
from pathlib import Path
def mul(x,y,k=3,m=11):
    r=0
    while y:
        if y&1:r^=x
        x=(x<<1) ^ (m if x>>(k-1) else 0)
        y>>=1
    return r
def reduce(a,B):
    for j in sorted(B, reverse=True):
        if a>>j&1:a^=B[j]
    return a
def span(vecs):
    B={}
    for v in vecs:
        v=reduce(v,B)
        if v:B[v.bit_length()-1]=v
    return B
def solve(k):
    q=1<<k
    M=11 if k==3 else 19
    def coeff(f):
        return sum((f(1<<j)^f(1<<i)^f((1<<j)|(1<<i)))<<h for h,(i,j) in enumerate(itertools.combinations(range(2*k),2)) if i<k)
    goal=[coeff(lambda z:mul(z%q,z>>k,k,M)>>j&1) for j in range(k)]
    G=span(goal); groups=defaultdict(set)
    for u,v in itertools.combinations(range(1,q*q),2):
        if (u^v)<v:continue
        a=coeff(lambda z:((u&z).bit_count() & (v&z).bit_count())&1)
        if a:groups[reduce(a,G)].add(a)
    assert 0 not in groups and max(map(len,groups.values()))==1
    lower=next(t for t in range(k,2*k+4) if (1<<(t-k))-1>=t)
    return dict(word_bits=k,target_dim=len(G),cosets=len(groups),max_size=1,lower_bound=lower)
if __name__=='__main__':
    data=[solve(3),solve(4)]
    print(data)
    Path('scalar_bounds.json').write_text(json.dumps(data,indent=2))