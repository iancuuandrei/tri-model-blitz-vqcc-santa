# SPDX-License-Identifier: Apache-2.0
"""Independent mathematical and combinatorial certificates for the delivered order."""
from functools import reduce
from operator import xor
from pathlib import Path
import json
import numpy as np
from trace_plan import bits,column,parity,mul,plan,minimal_relations

def rank(items):
    piv={}
    for v in items:
        while v:
            j=v.bit_length()-1
            if j not in piv:piv[j]=v;break
            v^=piv[j]
    return len(piv)

def cover(rows,N,W):
    # At any marked coordinate at most W selected rows can overlap.
    # All rows missing every mark are charged individually. Minimize the
    # resulting integral upper bound by DP on the last marked coordinate.
    ends=[[] for _ in range(N)]
    for l,r in rows:ends[r].append(l)
    cost=np.zeros(N+1,dtype=np.int32)
    previous=[]
    for i,ls in enumerate(ends):
        prev=int(cost[:i+1].argmin())
        cost[i+1]=W+cost[prev]
        previous.append(prev-1)
        for l in ls:cost[:l+1]+=1
    best=int(cost.min())
    marks=[]
    i=int(cost.argmin())-1
    while i>=0:
        marks.append(i)
        i=previous[i]
    uncovered=sum(not any(l<=i<=r for i in marks) for l,r in rows)
    assert best==uncovered+W*len(marks)
    return dict(bound=best,marks=sorted(marks),missed=uncovered)
def check():
    rows=[(next(bits(c))-70,c.bit_length()-1-70) for c in minimal_relations(range(70,4096))]
    assert len(rows)==3395 and len({l for l,r in rows})==len(rows)==len({r for l,r in rows})
    certs=[]
    for width in (14,20,25):
        out,ends,checks=plan(lanes=width)
        d=cover(rows,4026,width)
        assert d['bound']==len(checks)
        d['width']=width
        d['marks']=[t+70 for t in d['marks']]
        d['weight']=sum(c[-1] for c in checks)
        d['touched']=sum(bool(m) or k>=0 for m,k in zip(out,ends))
        certs.append(d)
    ex=[1]
    for i in range(1,4095):ex.append(mul(ex[-1],2))
    assert len(set(ex))==4095 and mul(ex[-1],2)==1
    assert rank(column(x) for x in ex)==631
    cosets={}
    for m in (117,195,273,315,455,585,819,1365,4095):
        h=[ex[j*4095//m] for j in range(m)]
        v=reduce(xor,map(column,h))
        assert v==1
        counts=[]
        # An exponent shift multiplies the field weight at x by x^shift.
        # Rank over GF(2) equals the size of the union of doubling orbits.
        for shift in range(m):
            counts.append(len({((i+shift)<<j)%m for i in range(106) for j in range(12)}))
        assert rank(column(x) for x in h)==counts[0]
        cosets[m]=dict(rank=counts[0],nullity=m-counts[0],best_shift=counts.index(min(counts)),weighted_rank=min(counts))
    cubes=set(mul(x,mul(x,x)) for x in ex)
    assert len(cubes)==1365
    def tr(x):
        y=0
        for k in range(12):y^=x;x=mul(x,x)
        assert y in (0,1)
        return y
    # All 4095 contractions, reduced to multiplication of public masks.
    prod=[[mul(1<<j,1<<(2*k)) if k<6 else mul(1<<j,ex[2*k]) for k in range(12)] for j in range(12)]
    t=[tr(i) for i in range(4096)]
    lg={a:i for i,a in enumerate(ex)}
    xp=[[(lg.get(prod[j][k]^prod[k][j])) for k in range(12)] for j in range(12)]
    hist={10:0,12:0}
    for l in range(4095):
        mat=[sum((0 if z is None else t[ex[(z+l)%4095]])<<j for j,z in enumerate(line)) for line in xp]
        q=rank(mat)
        assert q==(10 if ex[l] in cubes else 12)
        hist[q]+=1
    weights=[0,273,91,364,182,728]
    masks=[]
    for k in range(1,7):
        h={5:0,3:0,1:0}
        for m in range(1,1<<k):
            for d in (5,3,1):
                if reduce(xor,(ex[weights[j]*((1<<d)+1)%4095] for j in bits(m))):
                    h[d]+=1
                    break
            else:raise AssertionError(m)
        masks.append(h)
    assert masks[-1]=={5:60,3:2,1:1}
    universals=[]
    for W in (14,20,25):
        n=4026
        universals.append(dict(width=W,cut_bound=(n-1)*W//106,disjoint_lane_bound=W*(n//107)))
    data=dict(order='70..4095',field_rank=631,full_relations=3464,scan_relations=len(rows),
              shortest=min(r-l+1 for l,r in rows),upper_certificates=certs,cosets=cosets,
              polar_ranks=hist,highest_twist_by_prefix=masks,order_independent=universals)
    Path('receipts/certificates.json').write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2))
if __name__=='__main__':check()
