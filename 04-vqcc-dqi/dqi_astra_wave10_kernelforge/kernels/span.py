# SPDX-License-Identifier: Apache-2.0
"""Exact closure and fixed-span certificates with no orbit assumption."""
from pathlib import Path
from itertools import combinations
from collections import Counter
import json
from seeds import mul
root=Path(__file__).resolve().parents[1]
def power(x):return x.bit_length()-1
def xor(items):
    y=0
    for z in items:y^=z
    return y
def outer(a,b):
    return sum(b<<(12*j) for j in range(12) if a>>j&1)
def basis(rows):
    by={};rel=[]
    for i,x in enumerate(rows):
        v=1<<i
        while x:
            m=power(x)
            if m not in by:by[m]=x,v;break
            r,t=by[m];x^=r;v^=t
        if not x:rel.append(v)
    return by,rel
def rank(rows):return len(basis(rows)[0])
def span(B):
    s=[0]
    for v in B:s += [v^u for u in s]
    return s
def allrankone(ts):
    # For each a, compute all b with a b^T zero modulo the feature span.
    D,kernel=basis([outer(a,b) for a,b,*_ in ts])
    pivots=sorted(D,reverse=True)
    def rem(x):
        for i in pivots:
            if x>>i&1:x^=D[i][0]
        return x
    proj=[rem(1<<j) for j in range(144)]
    vec=[0]*12;dirs=[]
    for i in range(1,4096):
        a=i^(i>>1);j=12*power(i&-i)
        vec=[v^proj[j+k] for k,v in enumerate(vec)]
        null=basis(vec)[1]
        dirs.extend((a,b) for b in span(null)[1:])
    return len(D),dirs
def check_d6(rows):
    # Every two different subsets of size <=3 have different syndromes.
    # This proves that no nonempty dependence has size <=6.
    h=set()
    for k in range(4):
        for p in combinations(rows,k):
            x=xor(p)
            if x in h:return False,len(h)
            h.add(x)
    return True,len(h)
def projected(rows,D):
    def rem(x):
        for k in sorted(D,reverse=True):
            if x>>k&1:x^=D[k][0]
        return x
    return [rem(t) for t in rows]
def singles():
    summary=[]
    for p in sorted((root/'kernels/seeds').glob('*.dat')):
        if p.name.startswith('wr'):continue
        ts=[tuple(map(int,l.split())) for l in p.read_text().splitlines()]
        n,L=allrankone(ts)
        assert set((a,b) for a,b,w in ts).issubset(L)
        entry=dict(seed=p.stem,gates=len(ts),ambient_rank=n,rank_one=len(L))
        assert n==len(ts)
        assert all(w for a,b,w in ts)
        for i,j in __import__('itertools').product(range(12),repeat=2):
            assert xor(w for a,b,w in ts if (a>>i)&(b>>j)&1)==mul(1<<i,1<<j)
        if n==len(L):entry.update(forced=n)
        else:
            assert n==42 and len(L)==49
            _,rels=basis(outer(a,b) for a,b in L)
            lookup={(a,b):c for a,b,c in ts}
            assert len(rels)==7 and xor(rels)==(1<<49)-1 and sum(r.bit_count() for r in rels)==49
            for r in rels:
                assert r.bit_count()==7
                assert len({lookup.get(t,0) for i,t in enumerate(L) if r>>i&1})==7
            entry.update(forced=42,disjoint_sevens=7)
        summary.append(entry)
    print(Counter((s['ambient_rank'],s['rank_one'],s.get('forced')) for s in summary),flush=True)
    return summary
def wronskian():
    path=next((root/'folded/stack/fixed_input').rglob("minor_constraints_22181.json"))
    p=json.loads(path.read_text())
    ts=list(zip(p['sample_features'],p['rhs'],p['constraint_rows'],strict=True))
    for j in range(12):
        for k in range(12):
            selected=[(v,u) for (a,b),v,u in ts if (a>>j)&(b>>k)&1]
            w=mul(1<<j,1<<k)
            assert xor(v for v,u in selected)==w^(mul(w,1<<k)<<12)
            assert not xor(u for v,u in selected)
    r,dirs=allrankone(p['sample_features'][:63])
    assert len(ts)==77 and set(dirs)==set(map(tuple,p['sample_features'])) and r==63
    assert rank(p['constraint_rows'])==14
    # Compare independently recomputed 62-term witness to this exact ambient space.
    winner=[tuple(map(int,l.split())) for l in (root/'kernels/seeds/wr0.dat').read_text().splitlines()]
    coeff={(x,y):z for x,y,z in winner}
    assert len(coeff)==62 and set(coeff)<=set(dirs)
    for i in range(12):
        for j in range(12):
            z=mul(1<<i,1<<j)
            assert xor(w for a,b,w in winner if (a>>i)&(b>>j)&1)==z^(mul(z,1<<j)<<12)
    achieved=[u^(coeff.get(tuple(pair),0)<<14)^(v<<14) for pair,v,u in ts]
    assert rank(achieved)==14
    C=[(v<<14)^u for _,v,u in ts if not (u&~0x8e5)]
    E=[(v<<14)^u for _,v,u in ts if u&~0x8e5]
    assert len(C)==56 and rank(x&16383 for x in C)==6
    D,rels=basis(E)
    assert len(E)==21 and len(D)==17
    hist=Counter()
    for t in span(rels)[1:]:
        sub=[x for j,x in enumerate(E) if t>>j&1]
        a,b=rank(x&16383 for x in sub),rank(sub)
        assert a<b
        hist[str((len(sub),a,b))]+=1
    V=projected(C,D)
    # A size-6 relation is allowed. Only need distance >=5 on C modulo E.
    pass4,total4=check_d4(V)
    assert pass4
    pass6,total6=check_d6(C)
    assert pass6
    # Stronger: exclude every projected dependence up to size 5.
    S={xor(q) for k in range(3) for q in combinations(V,k)}
    assert not any(xor(q) in S for q in combinations(V,3))
    # Distance >=6 in projected C bounds any consistent C by 7. A
    # [8,2,6] code is impossible. At most one consistent relation globally.
    base_rank,base_dirs=allrankone(winner)
    print('W rank',r,'rank-one',len(dirs),'core',len(C),'exterior',len(E),'syndromes',total6,total4,'E',hist,'rank62 closure',base_rank,len(base_dirs),flush=True)
    return dict(ambient=r,directions=len(dirs),constraint_dimension=14,core=len(C),core_label_rank=6,
        exterior=len(E),exterior_augmented_rank=17,relations=dict(hist),size_le_3=total6,
        projected_size_le_2=total4,projected_lower_distance=6,winner_closure=[base_rank,len(base_dirs)],optimum=62)
def check_d4(rows):
    h=set()
    for k in range(3):
        for p in combinations(rows,k):
            x=xor(p)
            if x in h:return False,len(h)
            h.add(x)
    return True,len(h)
if __name__=='__main__':
    data={'pair':wronskian(),'multipliers':singles()}
    (root/'receipts/span.json').write_text(json.dumps(data,indent=2)+'\n')