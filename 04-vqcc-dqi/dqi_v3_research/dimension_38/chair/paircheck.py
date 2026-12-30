# SPDX-License-Identifier: Apache-2.0
from project import *
for typ,x,t in windows('sameB_38601'):
    if int(x['i'])!=14374: continue
    for z in range(3):
        q=profile(peel(t),z); R=12;H=len(q)//2
        for v,s,ml,mh in parity(q,13):
            low=[w+((w^(v&i).bit_count())&1)for i,w in enumerate(q)]
            sp=W(low)
            cand=[u for u in range(1,len(q)) if s-sp[u]>=H]
            def legal(i,j):return abs(2*H+sp[i]+sp[j])<=s-sp[i^j]
            graph={u:{v for v in cand if v!=u and legal(u,v)}for u in cand}
            def clq(S,a):
                if a==0:return 1
                S=S.copy();res=0
                while len(S)>=a:
                    u=min(S,key=lambda i:len(graph[i]&S)); S.remove(u)
                    res+=clq(graph[u]&S,a-1)
                return res
            print(z,v,s,len(cand),sorted(len(a)for a in graph.values()),clq(set(cand),R))
