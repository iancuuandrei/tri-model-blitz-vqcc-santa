"""Independent, local-oracle degree bounds. All arithmetic here uses integer lookup data."""
from digits import *
WIN=(28,24,12,27,3)
def mobius(v,a):
    x=v.copy()
    for i in range(a):
        s=x.reshape((-1,2,1<<i))
        s[:,1,:]^=s[:,0,:]
    return x
def grade(v,a):
    coeff=mobius(v,a)
    assert np.array_equal(mobius(coeff,a),v)
    wt=np.array([i.bit_count() for i in range(1<<a)],np.int32)
    return int(wt[coeff!=0].max(initial=0))
def bound(t=WIN):
    p,n,J,L,r=t
    rows=[]
    for j,(a,s,ds) in enumerate(tables(*t)):
        m=p-j
        w=ds&((1<<m)-1)
        vals=[(w>>i)&1 for i in range(m)]+[w*0]
        ar=[grade(v,a) for v in vals]
        d=np.zeros((m+1,m+1),np.int32)
        for i in range(m+1):
            for b in range(i):
                d[i,b]=d[b,i]=max(0,grade(vals[i]^vals[b],a)-1)
        seen={m}
        cost=0
        while len(seen)<=m:
            z,y=min((int(d[i,b]),b) for i in seen for b in range(m+1) if b not in seen)
            cost+=z
            seen.add(y)
        # Independent binary column loads may even use arbitrary affine recombinations
        # of all columns. Required number of simultaneous independent high-degree
        # masks at degree >= q is rank of that row restriction.
        W=mobius(w,a)
        ranks=[]
        for q in range(2,a+1):
            pivots={}
            for i,b in enumerate(W):
                if i.bit_count()<q:continue
                v=int(b)
                while v:
                    k=v.bit_length()
                    if k not in pivots:
                        pivots[k]=v
                        break
                    v^=pivots[k]
            ranks.append(len(pivots))
        # Verify prefix address completeness by exact integer representatives
        rows.append(dict(j=j,a=a,width=m,symmetric=bool(s),addresses=len(w),distinct=len(set(w)),degrees=ar[:-1],
            degrees_from_low=sum(int(d[(i-1)%(m+1),i]) for i in range(m+1)),
            equalities_mst=cost,ranks=ranks,rank_sum=sum(ranks)))
    totals={k:sum(r[k] for r in rows) for k in ('addresses','distinct','degrees_from_low','equalities_mst','rank_sum')}
    return dict(params=t,rows=rows,totals=totals)
if __name__=='__main__':
    d=bound()
    for row in d['rows']: print(row['j'],row['a'],row['equalities_mst'],row['rank_sum'])
    print(d['totals'])
    save('bounds',d,['bound.py','common.py','digits.py'])
