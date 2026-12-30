# SPDX-License-Identifier: Apache-2.0
"""Width obstruction for the literal no-recompute dual64 accumulation."""
from isolated import du, s1, g24, F, tw
from collections import Counter
import json
from pathlib import Path

def rank(items):
    piv={}
    for x in items:
        while x:
            k=x.bit_length()-1
            if k not in piv:
                piv[k]=x
                break
            x^=piv[k]
    return len(piv)

def biform(L,R,w):
    out=0
    for j in range(w):
        if L>>j&1:out|=R<<(j*w)
    return out

def cut():
    t=du.multiplication_tensor()
    assert len(t)==42
    equal=all(l==r for l,r,z in t)
    rk=rank(biform(l,r,12) for l,r,z in t)
    print('full biform rank',rk,'symmetric',equal)
    assert rk==len(t) and equal
    counts=Counter()
    witness={};removed=Counter()
    for v in range(1,4096):
        active=[(i,o) for i,(l,r,o) in enumerate(t) if (l&v).bit_count()&1]
        r=rank(o for i,o in active)
        counts[r]+=1
        for j,_ in active:removed[rank(o for i,o in active if i!=j)]+=1
        if r not in witness:witness[r]=(v,[i for i,o in active])
    print(counts,min(counts),witness[min(counts)])
    print(removed)
    lower=24+min(removed)
    # All outer AND outputs reach both halves.
    upper=s1.tensor()
    assert all(z&4095 and z>>12 for _,_,z in upper)
    # Check independence of all rank-one coefficient matrices.
    first_rank=rank(biform(l,r,24) for l,r,z in upper)
    assert first_rank==99
    def layout(x):return (x&63)|((x>>6)<<12)
    from random import Random
    rows=tw.quadratic_basis(12)['to_tower']
    def lin(n):
        y=0
        for i,k in enumerate(rows):
            if n>>i&1:y^=k
        return y
    def pull(x):return lin(x&4095)|(lin(x>>12)<<12)
    blocked=[];pulled=[]
    for a,b,o in t:
        L=pull(layout(a));R=pull(layout(b)<<6)
        pulled.append((L,R))
        S=[w for _,_,w in upper if (w&L).bit_count()%2 or (w&R).bit_count()%2]
        blocked.append((len(S),rank(S)))
    print('first possible inner product',Counter(b for a,b in blocked),min(a for a,b in blocked))
    assert all(r==24 for _,r in blocked)
    # Third differences kill every binary quadratic or affine expression
    # in the physical u and aggregate W. A full rank minor is a certificate.
    def eval42(word):
        u=word&0xffffff;t=word>>24
        z=g24.mul24(u,u^(u>>12))|(g24.mul24(u^(u>>12),t)&~4095)
        return sum((((z&l).bit_count() & (z&r).bit_count())&1)<<i for i,(l,r) in enumerate(pulled))
    rng=Random(407624)
    def third():
        x,y,z=[rng.getrandbits(48) for _ in range(3)]
        return eval42(x)^eval42(y)^eval42(z)^eval42(x^y)^eval42(x^z)^eval42(y^z)^eval42(x^y^z)
    cert=[third() for _ in range(80)]
    print('independent over degree<=2',rank(cert))
    assert rank(cert)==42 and min(counts)==12 and lower==35
    # Lower bound on repeated outer nonlinear gates before using phase17.
    needed=[]
    for L,R in pulled:
        needed.append(sum((1<<j) for j,(_,_,w) in enumerate(upper)
                           if (w&L).bit_count()%2 or (w&R).bit_count()%2))
    sets=Counter()
    for v in range(1,4096):
        active=[i for i,(l,r,o) in enumerate(t) if (l&v).bit_count()&1]
        once=twice=0
        for i in active:
            twice|=once&needed[i];once|=needed[i]
        for j in active:
            sets[twice|(once&~needed[j])]+=1
    print('union support',len(sets),min(x.bit_count() for x in sets),Counter(x.bit_count() for x in sets))
    assert list(sets)==[(1<<99)-1]
    weight=[w for l,r,w in upper]
    def pack(order):
        out=[]
        for j in order:
            for basis in out:
                if len(basis)<24 and rank(weight[i] for i in [*basis,j])==len(basis)+1:
                    basis.append(j);break
            else:out.append([j])
        return out
    order=list(range(99));part=pack(order)
    for _ in range(50):
        if len(part[3])==24:break
        rng.shuffle(order)
        trials=pack(order)
        if tuple(map(len,trials))>tuple(map(len,part)):part=trials
    print('independent columns',list(map(len,part)))
    assert sorted(j for basis in part for j in basis)==list(range(99))
    assert all(rank(weight[i] for i in basis)==len(basis) for basis in part)
    repeats={e:sum(max(0,len(basis)-(889-e-11)) for basis in part) for e in (864,865)}
    print('min extra repeats',repeats)
    # Probe the occupied rows of the fixed #76 phase leaf just before the CZs.
    import phase17_component as ph
    from isolated import ft, GF
    def leaf(word):
        u=word&0xffffff;w=word>>24
        z=g24.mul24(u,u^(u>>12))|(g24.mul24(u^(u>>12),w)&~4095)
        D=ft.apply_linear(rows,z&4095);X=ft.apply_linear(rows,z>>12)
        a,b=D&63,D>>6
        ef=du.dual_product(a|((X&63)<<6),b|(X&~63))
        gf=GF(6)
        ef^=gf.square(a)^gf.mul(tw.quadratic_basis(12)['delta'],gf.square(b))
        q=ef&63
        for i,(l,r) in enumerate(ph.TABLE['raw']):
            q|=(((l&q).bit_count() & (r&q).bit_count())&1)<<(6+i)
        return q|((ef>>6)<<15)
    def third_leaf():
        x,y,z=[rng.getrandbits(48) for _ in range(3)]
        return leaf(x)^leaf(y)^leaf(z)^leaf(x^y)^leaf(y^z)^leaf(x^z)^leaf(x^y^z)
    rng=Random(407625)
    leafcert=[third_leaf() for _ in range(80)]
    print('leaf rank mod degree 2',rank(leafcert))
    assert rank(leafcert)==21
    late={e:sum(max(0,len(basis)-(889-e-21)) for basis in part) for e in (864,865)}
    print('replay with original cleanup',late)
    assert late=={864:80,865:84} and repeats=={864:40,865:44}
    result=dict(leaf_rank_mod_deg2=rank(leafcert),leaf_seed=407625,leaf_differences=leafcert,min_repeats_fixed_cleanup=late,
                outer_union_cuts=sum(sets.values()),outer_union_min=min(x.bit_count() for x in sets),basis_parts=part,
                min_extra_outer_repeats=repeats,rank_mod_deg2=rank(cert),cert_seed=407624,third_differences=cert,outer_required_rank_hist=dict(Counter(b for a,b in blocked)),first_support_min=min(a for a,b in blocked),outer_rank=first_rank,inner_rank=rk,symmetric=equal,rank_counts=dict(sorted(counts.items())),
                witness=witness[min(counts)],before_last_counts=dict(sorted(removed.items())),min_extra_at_inner_cut=lower,minimum_peak_864=864+lower,
                minimum_peak_865=865+lower)
    Path('cut.json').write_text(json.dumps(result,indent=2)+'\n')
    print('minimum extras',lower)
if __name__=='__main__':cut()

