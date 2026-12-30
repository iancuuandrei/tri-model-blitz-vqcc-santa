# SPDX-License-Identifier: Apache-2.0
from r39base import *
from enumerate39 import kcore
ps=[(i,peel(t['terms']))for i,t in enumerate(cases)]
for i,t in ps[2:3]:
    a=tuple(zip(*t));n=len(t)
    rr=np.array(ranks(t,0));H=len(rr)//2
    assert a[0]==a[1]
    stats=Counter()
    for p,s,L,lo,hi in candidates(rr,n-1):
        cs,ok=kcore(L,lo,hi,s,n-1)
        if not len(cs):continue
        support=Counter((int(lo[u]),int(hi[u]),int(L[u]))for u in cs)
        stats[(s,len(cs),int(lo.sum()),sum(int(hi[u])for u in cs),tuple(sorted(support.items())))]+=1
    print(i,'H',H,stats.most_common(20),flush=True)
