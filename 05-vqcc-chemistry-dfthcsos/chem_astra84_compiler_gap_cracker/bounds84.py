# SPDX-License-Identifier: Apache-2.0
"""Finite, exact bounds for the restricted separated high/low write model."""
from core84 import *
from planes84 import coeffs,G555
from collections import Counter
def count_bound(H,L,m):
    # A nonzero write is a rank 1 or 2 H by L binary matrix times a nonzero m-vector.
    # An unordered subset is enough: repetitions of the same term cancel.
    a,b=1<<H,1<<L
    one=(a-1)*(b-1)
    two=one*(a-2)*(b-2)//6
    N=(one+two)*((1<<m)-1);s=comb=1;w=0;bits=H*L*m
    log=[]
    while s.bit_length()<=bits:
        log.append((w,bits-s.bit_length()))
        w+=1;comb=comb*(N-w+1)//w;s+=comb
    t,neglog=log[-1]
    return dict(H=H,L=L,m=m,bits=bits,distinct_atoms=str(N),generic_min=t+1,probability_below_at_most_pow2=-neglog,lower_40=max(k+1 for k,v in log if v>=40))
def fixed_bound(X):
    # Let R be the high flattening. If 2W = rank(R)+1, all paired columns
    # must lie inside a common one-dimensional extension of R. A binary
    # plane in that extension has a nonzero column in R. Enumerate these
    # and all its plane completions, indexed by quotient syndrome.
    H,L,m=X.shape;R=lead._span([pack(z) for z in X.reshape(H,L*m)])
    def red(v):
        for j in sorted_piv:
            if v>>j&1:v^=R[j][0]
        return v
    sorted_piv=sorted(R,reverse=True)
    rr=len(R);assert rr%2==1
    units=[red(1<<j) for j in range(m*L)]
    proj=[[0]*m]
    for y in range(1,1<<L):
        b=(y&-y).bit_length()-1
        proj.append([a^b for a,b in zip(proj[y&(y-1)],units[b*m:b*m+m])])
    groups=Counter();seen=set();internal=0
    for y in range(1,1<<L):
        Z={};K=[]
        for i,v in enumerate(proj[y]):
            t=lead._add(Z,v,1<<i)
            if t is not None:K.append(t)
        for mask in range(1,1<<len(K)):
            s=xor(K,mask);internal+=1
            for z in range(1,1<<L):
                if z==y:continue
                key=(s,*sorted([z,y,z^y]))
                if key in seen:continue
                seen.add(key);groups[xor(proj[z],s)]+=1
    direct=groups.pop(0,0);best=max(groups.values(),default=0)+direct
    # Even granting two dimensions to every admissible plane, there
    # are too few. Rank-one terms are embeddable in a plane, but that
    # plane may leave the extension. At most one effective singleton
    # can occur when 2W=rr+1. In that case the whole span equals R.
    assert 2*best<rr and 2*direct+1<rr
    return dict(H=H,L=L,m=m,rank=rr,independent_lower=(rr+1)//2,rank_one_in_R=internal,
        distinct_planes_with_intersection=len(seen),inside=direct,extensions=len(groups),max_planes_in_one_extension=best,
        exact_lower=(rr+1)//2+1)
def lowerfold(x,y):
    # m independent outputs at 16; on 8 rows all other columns share the
    # half bit as their high function. Certify the direct summand, not just its dimension.
    d=dbits(x^y);idx,fan=colbasis(mixes(d,16));m=len(idx)
    X=mixes(d,8)[:1472].reshape(184,8,30)[:,1:,:]
    Z=X.copy()
    for b,f in zip(idx,fan):
        for j in bits(f):Z[:,:,j]^=X[:,:,b]
    assert np.array_equal(Z,Z[np.arange(len(Z))%2])
    r=len(colbasis(Z[1])[0])
    rankX=184-len(null(X.reshape(184,-1).T))
    rankU=184-len(null(X[:,:,idx].reshape(184,-1).T))
    assert rankX==7*m+1 and rankU==7*m and r>0
    return dict(m=m,high_rank=rankX,core=rankU,quotient_matrix_rank=r,min_writes=(7*m+1)//2+r)
def run():
    y=table('77')[0];x,z=ends(y,1)
    X=mixes(dbits(x^z),8)[:1472].reshape(184,8,30)[:,1:]
    Z=fixed_bound(X)
    print(Z,flush=True)
    G={}
    for k in [12,14]:
        A,ix,fan=coeffs(*ends(y,k))
        G[k]=[fixed_bound(A[:,cols]) for cols in G555]
        print(k,G[k],flush=True)
    folded={}
    y,r=table('f10')
    for k in r['followers']:
        folded[k]=lowerfold(*ends(y,k))
    print(folded)
    cnt=[count_bound(*x) for x in [(183,7,30),(91,5,23),(91,15,23),(91,15,24),(91,5,24),(91,15,30)]]
    print([(v['generic_min'],v['probability_below_at_most_pow2']) for v in cnt])
    save('bounds.json',dict(B1=Z,three_fives=G,fold=folded,counting=cnt,peak=rss()))
if __name__=='__main__':run()
