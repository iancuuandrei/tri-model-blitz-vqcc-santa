# SPDX-License-Identifier: Apache-2.0
"""Exact rank-62 obstruction for any one-direction extension of the seed span.
Use cosets.cpp first and check the independent ambient-63 proof in span.py.
"""
from span import root,outer,basis,rank,allrankone,power,xor
from collections import Counter
import json,itertools
def run():
    t=[tuple(map(int,l.split())) for l in (root/'kernels/seeds/wr0.dat').read_text().splitlines()]
    D,H=basis(outer(a,b) for a,b,w in t);assert not H
    def diff(x):
        r=0
        while x:
            z,m=D[power(x)];r^=m;x^=z
        return r
    r,L=allrankone(t)
    groups=[[i for i in range(len(t)) if t[i][1]==b] for b in sorted(set(b for a,b,w in t))]
    assert r==62 and len(L)==67 and Counter(map(len,groups))=={1:52,2:5}
    assert set(L)=={(xor(t[i][0] for i in sub),t[g[0]][1]) for g in groups for k in range(1,len(g)+1) for sub in itertools.combinations(g,k)}
    maxa=max(Counter(a for a,b in L).values())
    assert maxa<3
    labels=[xor(t[i][2] for i in sub) for g in groups for k in range(1,len(g)+1) for sub in itertools.combinations(g,k)]
    assert len(set(labels))==67 and 0 not in labels
    triples=[s for s in itertools.combinations(labels,3) if not xor(s)]
    assert len(triples)==5 and len(set(itertools.chain(*triples)))==15
    p=json.loads(next((root/'folded/stack/fixed_input').rglob("minor_constraints_22181.json")).read_text())
    big=set(map(tuple,p['sample_features']))-set(L)
    assert len(big)==10
    hist=Counter();cases=Counter();dimensions=Counter();skipped=checked=0
    for ln in (root/'receipts/wr-cosets.dat').read_text().splitlines():
        n,*l=map(int,ln.split())
        assert len(l)==n
        hist[n]+=1
        if n<5:continue
        a=[outer(i>>12,i&4095) for i in l]
        u=[diff(v^a[0]) for v in a]
        mask=0
        for h in u:mask|=h
        live=[g for g in groups if any(mask>>i&1 for i in g)]
        items=[i for g in live for i in g];d=len(items)
        # One independent coordinate per seed term, plus the external generator.
        if d>12:
            assert d==62 and {(i>>12,i&4095) for i in l}==big
            cases['63-span']=cases['63-span']+1
            continue
        def compress(v):return sum((v>>j&1)<<i for i,j in enumerate(items))
        dirs=[compress(v)^(1<<d) for v in u]
        dirs+=[compress(sum(1<<j for j in sub)) for g in live for k in range(1,len(g)+1) for sub in itertools.combinations(g,k)]
        assert rank(dirs)==d+1
        target=[sum((t[i][2]>>j&1)<<k for k,i in enumerate(items)) for j in range(24)]
        h=rank(target)
        dimensions[str((d,h))]+=1
        if d-h<=1:
            # At q exterior terms the gain on the independent touched groups
            # is at most (q-1)+(d-h). No strict improvement is possible.
            cases['small-nullity']+=1
            continue
        cases['quotient-check']+=1
        T=basis(target)[0];piv=sorted(T,reverse=True)
        def reduce(x):
            for j in piv:
                if x>>j&1:x^=T[j][0]
            return x
        free=sorted(set(range(d+1))-set(piv))
        pr=[sum(((reduce(x)>>j)&1)<<i for i,j in enumerate(free)) for x in dirs]
        size=1<<len(free)
        hits=[sum((1<<i) for i,v in enumerate(pr) if (v&x).bit_count()%2==0) for x in range(size)]
        for x in range(1,size):
            for y in range(x+1,size):
                if x^y<=y:continue
                bits=hits[x]&hits[y]
                chosen=[z for i,z in enumerate(dirs) if bits>>i&1]
                checked+=1
                assert rank(chosen+target)>rank(chosen),(l,x,y)
    assert cases['63-span']==1
    print(hist,cases,dimensions,'subspaces',checked,'same first factor max',maxa)
    return dict(cosets_ge4=hist,cases=cases,dims=dimensions,subspaces=checked,maxa=maxa,disjoint_triples=5,minimum=62)
if __name__=='__main__':
    data=run()
    (root/'receipts/pair-extension.json').write_text(json.dumps(data,indent=2)+'\n')