# SPDX-License-Identifier: Apache-2.0
"""Ablate conditional rank reduction on the third six-output block.
Solve five columns, then derive high annihilators from their residuals.
The support of the last column pays the remaining high restrictions.
No intermediate from the first search is needed."""
from discover import *
def alternate(t,sl,V,P,rng,budget=24):
    H=[[a for a in t.holes[i] if a%16>=3 or not odd(toggle(a)[2]&V)] for i in sl]
    X=[t.X[t.J[i]] for i in sl];b=len(X)
    need=sum(odd(V&t.p[t.J[i]])<<j for j,i in enumerate(sl))
    if b!=6:return
    free=max(range(b),key=lambda j:len(H[j]))
    if len(P)+len(H[free])<113:return
    vv=contractions(P,H,rng)
    for it,v in enumerate([32767,*vv[:budget]]):
        if sum(odd(u&v)or odd(z&v)for u,z,*rest in P)+min(sum(odd(toggle(a)[0]&v)for a in h)for h in H)<71:continue
        first=restrict(X,H,P,V,need,rng,[v],[])
        if not first:continue
        n,Q,rows,maps,goal,Y,rank=first
        K=perp([y for j,x in enumerate(Y) if j!=free for y in x],75)
        assert len(K)>=5
        for trial in range(5):
            zs=[mul(rng.getrandbits(len(K)),K)for _ in range(3)]
            if len(span(zs))!=3:continue
            R=restrict([X[free]],[H[free]],P,V,(need>>free)&1,rng,[v],zs)
            if not R:continue
            replacement=R[3][0]
            prev=maps[free]
            for i in bits(prev^replacement):
                if i<len(P):goal^=odd(V&P[i][2]&P[i][3])<<free
                else:
                    a=H[free][i-len(P)]
                    if a%16==0:goal^=odd(V&toggle(a)[2])<<free
            maps[free]=replacement;Y[free]=R[5][0]
            rows=transpose([x for col in Y for x in col])
            T=span(Q)
            rows=[sum(solve(T,(a>>(15*j))&32767)<<(n*j) for j in range(b))for a in rows]
            rows.append(mul(V&U,rows));r=len(span(rows))
            assert r<=72
            for terms,m,meta in pairs(rows,n,b,V,rng,count=180,dmax=n-1):
                if m!=goal:continue
                val=[(mul(y,Q),mul(z,Q),a,c,f) for y,z,a,c,f in terms]
                verify_matrix(val,Y,V,goal)
                meta.update(indices=sl,products=len(terms),low=[v],high=3,rank_before=rank,
                            rank_after=r,free=free,nullity=len(K),step=it)
                return val,maps,H,meta
