# SPDX-License-Identifier: Apache-2.0
from math155 import *
from collections import Counter
import kmb77,build
def dmin(pairs,dim):
    mat=[sum(((x>>j)&1)<<i for i,x in enumerate(pairs)) for j in range(dim)]
    N=null(mat,len(pairs));assert len(N)<=18
    even=((1<<len(pairs))-1)//3
    best=len(pairs)//2;witness=0;cw=[]
    for i in range(1,1<<len(N)):
        z=dot(i,N);d=((z|(z>>1))&even).bit_count()
        if d<best:best=d;witness=z
        cw.append((((z|(z>>1))&even),z))
    d2,v,w=min(((a|b).bit_count(),x,y) for i,(a,x) in enumerate(cw) for b,y in cw[:i])
    return dict(rank=rank(pairs),nullity=len(N),distance=best,witness=hex(witness),min_two_support=d2,min_two_witness=[hex(v),hex(w)],max_unimprovable=d2-1)
def fixed_pair(k):
    # Evaluate the scripted transition on each bank at low=0.
    x,y=endpoints(k)
    wires=[pack((np.arange(0,1472,8)>>j)&1) for j in range(11)]
    wires.extend(pack((x[:-1:8,j]>>b)&1) for j in range(5) for b in range(7))
    wires.extend([0]*82+[(1<<184)-1])
    pp=[]
    for op,*r in plan(k):
        if op=='product':
            a,b,t,u,v,out=r
            f,g=[dot(int(s,16),wires) for s in (u,v)]
            if 11<=t<46:
                pp.extend([w^((w&1)*wires[128]) for w in (f,g)])
            for j in each(int(out,16)):wires[j]^=f&g
        elif op=='add':
            for j in each(int(r[1],16)):wires[j]^=wires[r[0]]
        else:wires[r[0]]=0
    assert len(pp)==192
    for j in range(5):
        for b in range(7):assert wires[11+7*j+b]==pack((y[:-1:8,j]>>b)&1)
    return dmin(pp,184)
def four_bound(A):
    G=mixed(1,A,4)[1:]
    # Count the sum of dimensions of the rank-one subspaces a x V_a
    # inside each coordinate 4-slice. This upper-bounds their joint span.
    R=len(G);W=(R+1)//2
    hist=Counter()
    for B in itertools.combinations(range(1,16),4):
        V=[[r[i] for i in B] for r in G]
        # Contract the four low positions along each nonzero direction.
        total=0
        for a in range(1,16):
            p=next(each(a));J=[i for i in range(4) if i!=p]
            checks=[(i, a>>i&1) for i in J]
            projected=[sum((r[i]^(s*r[p]))<<(30*j) for j,(i,s) in enumerate(checks)) for r in V]
            total+=R-rank(projected)
        hist[total]+=1
    return dict(four_masks=mathsum(hist),rank_one_span_upper_hist=hist,threshold=W-1,ruled_out=sum(v for k,v in hist.items() if k<W-1))
def mathsum(x):return sum(x.values())
if __name__=='__main__':
    data={k:fixed_pair(k) for k in (1,2,3,6,9,11,13)}
    print(data,flush=True)
    stats={}
    for A in [1408,1473]:
        stats[A]=four_bound(A)
        print(A,stats[A],flush=True)
    save('distance.json',dict(local=data,four=stats))


