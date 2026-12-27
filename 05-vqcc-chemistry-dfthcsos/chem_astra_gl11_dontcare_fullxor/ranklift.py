# SPDX-License-Identifier: Apache-2.0
"""Exact partial 3+8 matrix completion in a noncoordinate basis.
Computes a rank and a first-product obstruction, never a circuit score."""
from linear import *
from archive import dump
from itertools import zip_longest
def lift(d):
    # Move x10 down to position 2 by adjacent three-CNOT swaps,
    # then set low2=x10+x2 while leaving h=x[2:10] in natural order.
    ops=[(i,j)for k in range(10,2,-1) for i,j in [(k,k-1),(k-1,k),(k,k-1)]]+[(3,2)]
    obs=[[0,0] for h in range(256)]; masks=[[0,0] for h in range(256)]
    lookup=[]
    for a,z in enumerate(d):
        x=a
        for c,t in ops:x^=((x>>c)&1)<<t
        h=x>>3;j=x>>2&1;s=35*(x&3)
        assert h==(a>>2)&255 and j==((a>>10)^(a>>2))&1
        val=sum(int(z[i])<<(7*i) for i in range(5))
        obs[h][j]|=val<<s;masks[h][j]|=((1<<35)-1)<<s
        lookup.append((h,j,s,val))
    FULL=(1<<140)-1
    # Common pure address columns have to be embedded as well. Choose
    # a linear section for each of the two projections separately.
    D=[1+2*h for h in range(256)]
    R=[[],[]];L=[[],[]];lower=[]
    for j in [0,1]:
        I=[h for h in range(256) if masks[h][j]==FULL]
        B=span([D[h] for h in I]);assert len(B)==9
        L[j]=[mul(solve(B,q),[obs[h][j] for h in I]) for q in D]
        R[j]=[(p[j]^r)&m[j] for p,m,r in zip(obs,masks,L[j])]
        lower.append(len(span([(obs[h][j]<<9)|D[h] for h in I])))
        S=span([R[j][h] for h in I]);vectors=[v for v,_ in S.values()]
        for h in range(256):
            mask=masks[h][j]
            if mask in [0,FULL]:continue
            u=solve(span([v&mask for v in vectors]),R[j][h])
            if u is not None:R[j][h]=mul(u,vectors)
    joint=[];B={}
    for h in range(256):
        if all(masks[h]) and add(B,R[0][h]|(R[1][h]<<140),0) is None:
            joint.append((R[0][h],R[1][h]))
    extra=[[],[]]
    for j in (0,1):
        S=span([p[j] for p in joint])
        for h in range(256):
            if masks[h][j] and add(S,R[j][h],0) is None:extra[j].append(R[j][h])
    joint.extend(zip_longest(*extra,fillvalue=0))
    systems=[span([q[j]for q in joint])for j in range(2)]
    rows=[]
    for h in range(256):
        v=[R[0][h],R[1][h]]
        if not all(masks[h]):
            j=int(bool(masks[h][1]))
            co=solve(systems[j],v[j])
            v[1-j]=mul(co,[q[1-j]for q in joint])
        rows.append((v[0]^L[0][h])|((v[1]^L[1][h])<<140))
    for h,j,s,v in lookup:assert rows[h]>>(j*140+s)&((1<<35)-1)==v
    rank=len(span([q<<9|u for q,u in zip(rows,D)]))
    assert rank>=max(lower)
    # A universal obstruction for every completion of this rank.
    # On a side whose visible columns already reach the minimum, any
    # further column in a minimum completion must be in their span there.
    # Project all 28 high quadratics modulo these two spaces and stack.
    from itertools import combinations
    projected=[0]*28
    side_quad_ranks=[]
    for j in (0,1):
        I=[h for h in range(256)if masks[h][j]==FULL]
        C=[(obs[h][j]<<9)|D[h] for h in I]
        B=span([sum(((v>>t)&1)<<i for i,v in enumerate(C)) for t in range(149)])
        assert len(B)==lower[j]
        def mod(v):
            for i in sorted(B,reverse=True):
                if v>>i&1:v^=B[i][0]
            return v
        Rj=[mod(sum((((h>>a)&(h>>b))&1)<<i for i,h in enumerate(I))) for a,b in combinations(range(8),2)]
        side_quad_ranks.append(len(span(Rj)))
        if lower[j]==rank:
            projected=[x|(y<<(256*j))for x,y in zip(projected,Rj)]
    stacked=len(span(projected))
    # When a side has full completion rank, restriction on that side
    # is injective. A nonlinear quadratic reducing to an affine function
    # on that side cannot belong to any minimum completion.
    restrictions=[]
    for j in (0,1):
        I=[h for h in range(256)if masks[h][j]==FULL]
        affine=span([sum(((D[h]>>t)&1)<<i for i,h in enumerate(I))for t in range(9)])
        restrictions.append((I,affine))
    pairs=list(combinations(range(8),2));ann=kernel(projected)
    candidates=[]
    for z in range(1,1<<len(ann)):
        poly=mul(z,ann)
        test=[p for p in bits(poly)]
        coeff=[0]*8
        for p in test:
            i,j=pairs[p]
            coeff[i]|=1<<j;coeff[j]|=1<<i
        # The polar form of a nonzero product of two linear forms has rank 2.
        if len(span(coeff))!=2:continue
        def at(h):
            return sum(((h>>pairs[p][0])&(h>>pairs[p][1]))&1 for p in test)&1
        deps=[j for j,(I,affine)in enumerate(restrictions)if lower[j]==rank and
              solve(affine,sum(at(h)<<i for i,h in enumerate(I)))is not None]
        candidates.append(dict(terms=[pairs[p] for p in test],affine_on=deps))
    # Extend the same argument to the next independent AND. Affine
    # translations of a chosen product give the same enlarged basis.
    def side_test(generators):
        pp=list(combinations(range(len(generators)),2))
        val=[generators[i]&generators[j] for i,j in pp]
        reduced=[0]*len(pp)
        def reduce_all(B,v):
            for i in sorted(B,reverse=True):
                if v>>i&1:v^=B[i][0]
            return v
        projections=[]
        for j in (0,1):
            if lower[j]!=rank:continue
            mask=sum(1<<h for h in range(256)if masks[h][j]==FULL)
            A=span([mask]+[x&mask for x in generators])
            O=span([mask]+[x&mask for x in addr]+
                   [sum(((obs[h][j]>>t)&1)<<h for h in bits(mask))for t in range(140)])
            assert len(O)==rank
            reduced=[r|(reduce_all(O,x&mask)<<(256*j)) for r,x in zip(reduced,val)]
            projections.append((mask,A))
        ann=kernel(reduced)
        assert len(ann)<=16
        T=span([(1<<256)-1,*generators])
        found=set()
        for m in range(1,1<<len(ann)):
            cond=mul(m,ann);rows=[0]*len(generators)
            for bit in bits(cond):
                i,j=pp[bit];rows[j]|=1<<i;rows[i]|=1<<j
            if len(span(rows))!=2:continue
            x=reduce_all(T,mul(cond,val))
            if x and all(solve(S,x&mask) is None for mask,S in projections):found.add(x)
        return sorted(found)
    # First-product test on the 256-point high algebra. Enumerate the
    # 10795 two-dimensional planes in its eight-dimensional linear part.
    addr=[sum(((h>>j)&1)<<h for h in range(256))for j in range(8)]
    bank=span([(1<<256)-1,*addr,*[sum(((x>>j)&1)<<h for h,x in enumerate(rows))for j in range(280)]])
    assert len(bank)==rank
    # Reduce the quadratic generators into true quotient coordinates.
    def rem(x):
        for i in sorted(bank,reverse=True):
            if x>>i&1:x^=bank[i][0]
        return x
    quad=[[rem(a&b) for b in addr] for a in addr]
    possible=side_test(addr)
    second=[len(side_test(addr+[v])) for v in possible]
    tests=found=0
    for i in range(1,256):
        a=[mul(i,C) for C in quad]
        for j in range(i+1,256):
            if (i^j)<=j:continue
            tests+=1;found+=int(mul(j,a)==0)
    assert tests==10795
    return dict(observed_side_ranks=lower,completion_rank=rank,lower_bound_reached=rank==max(lower),
                checked_words=len(lookup)*5,all_initial_planes=tests,available_first_products=found,
                rank_quadratic_quotient=len(span([x for r in quad for x in r])),
                restricted_quadratic_ranks=side_quad_ranks,stacked_quotient_rank=stacked,
                admissible_first_classes=len(possible),admissible_second_counts=second,no_two_gate_prefix=not any(second),
                product_candidates=candidates,no_first_product_at_minimum=(rank==max(lower) and all(t['affine_on'] for t in candidates)))
if __name__=='__main__':
    words=np.load(sys.argv[1])['angle_words']
    rows=[]
    for k in range(15):
        d=words[:,k*5:k*5+5]^(words[:,5*k-5:5*k] if k else 0)
        row=lift(d);rows.append(row);print(k,row,flush=True)
    dump(sys.argv[2],rows)
