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
def ablation(k,steps):
    d=np.load('inherited/guarded.npz');w=d['angle_words']
    dead=deadmask(w,d['tree_edges'])
    if k-1 not in CODED:dead[:,5*k:5*k+5]|=dead[:,5*k-5:5*k]
    t=Dataset(w,k,dead);check(t)
    rows=[]
    for it in range(steps):
        seed=1777*k+6201+it;rng=Random(seed);V=t.parity(rng)
        idx=sorted(range(t.b),key=lambda j:len(t.holes[j])+rng.random())
        P=[]
        for j in (0,6):
            for rep in range(8):
                sub=idx[j:len(idx)-8];rng.shuffle(sub);idx[j:len(idx)-8]=sub
                a=block(t,idx[j:j+6],V,P,rng,j//6)
                if a:break
            if not a:break
            P.extend(a[0])
        if len(P)!=76:continue
        # Both solvers see exactly the same raw input, H, pool and outputs.
        sl=idx[-6:]
        prior=block(t,sl,V,P,Random(seed+43),2)
        hit=alternate(t,sl,V,P,Random(seed+43))
        row=dict(seed=seed,control=len(prior[0]) if prior else None,candidate=hit[-1] if hit else None)
        print(k,row,flush=True);rows.append(row)
        if hit and prior and len(hit[0])<len(prior[0]):break
    return rows
if __name__=='__main__':
    data={}
    for k in [2,3,4,6,8,9,10,12,13,14]:
        data[k]=ablation(k,3)
        Path('rank_tests.json').write_text(json.dumps(data,indent=2)+'\n')
