# SPDX-License-Identifier: Apache-2.0
"""Generalized distances of the paired coefficient kernel, exact finite enumeration."""
from distance import *
import distance
def extend(space,v):
    if (space>>v)&1:return space
    s=space
    while s:
        j=(s&-s).bit_length()-1
        space|=1<<(j^v)
        s&=s-1
    return space
def dist(pp,dim):
    mat=[sum(((x>>j)&1)<<i for i,x in enumerate(pp)) for j in range(dim)]
    N=null(mat,len(pp))
    assert len(N)==9
    # Coordinate functionals on the relation space, two for each write.
    c=[sum(((z>>i)&1)<<j for j,z in enumerate(N)) for i in range(len(pp))]
    P=[(u,v,(1<<u)|(1<<v)) for u,v in zip(c[::2],c[1::2])]
    best={5:[],3:[],1:[]}
    seen={1};queue=[1]
    while queue:
        space=queue.pop()
        d=space.bit_count().bit_length()-1
        hit=[i for i,(u,v,x) in enumerate(P) if x&space==x]
        for j in best:
            if d<=j and len(hit)>len(best[j]):best[j]=hit
        if d>=5:continue
        for u,v,x in P:
            if x&space==x:continue
            if d==4 and space&((1<<u)|(1<<v)|(1<<(u^v)))==0:continue
            t=extend(extend(space,u),v)
            if t not in seen and t.bit_count()<=32:seen.add(t);queue.append(t)
    ret={}
    for d,hit in best.items():
        assert rank([z for i in hit for z in P[i][:2]])<=d
        ret[(9-d)//2]=dict(required_changed=96-len(hit),retained_indices=hit)
    return dict(subspaces_visited=len(seen),savings=ret)
if __name__=='__main__':
    distance.dmin=dist
    ans={}
    for k in (1,2,3,6,9,11,13):
        ans[k]=fixed_pair(k)
        print(k,ans[k],flush=True)
    save('weights.json',ans)

