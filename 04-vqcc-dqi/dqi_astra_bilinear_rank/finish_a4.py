"""Exact final 24 + 4 + 4 support tests in the original 78-coordinate space."""
import json
from pathlib import Path
from itertools import combinations
import fields as f
from fields import apply, coords, mul
from orbits import packed
from a4_orbits import kernel

MASK=((1<<156)-1)//3


def scale(v,c):
    a=v&MASK
    b=v^a
    t=(a<<1)^b^(b>>1)
    return (v if c&1 else 0)^(t if c&2 else 0)


def extend(base,rows):
    for x in rows:
        while x:
            k=(x.bit_length()-1)//2
            c=x>>(2*k)
            if k not in base:
                base[k]=scale(x,1 if c==1 else 5-c)
                break
            x^=scale(base[k],c)


def run():
    data=lambda name:json.loads(Path('results/cyclic_a4_'+name+'.json').read_text())
    for t in (1,2):
        test=data(f't{t}')
        assert test['exceptional_orbits']==test['single_long_survivors']==test['regular_pairs_surviving']==0
    assert data('t0')['single_long_survivors']==0
    for name in ['no4','one4_1','one4_2','one4_3']:
        assert not data('t0_'+name)['candidate_pairs']
    # The remaining possibilities have exactly two length-four orbits.
    T=list(map(int,Path('results/cyclic_a4_t0.in').read_text().splitlines()[1].split()))
    F,B,V,C,convert,M=f.layout(2,12)
    pairs=[(i,j) for i in range(12) for j in range(i,12)]
    product=[convert(mul(V[i],V[j])) for i,j in pairs]
    W=[packed(2,[x>>(2*k)&3 for x in product]) for k in range(12)]
    def outer(u):
        return packed(2,[M[u>>(2*i)&3][u>>(2*j)&3] for i,j in pairs])
    def normalize(x):
        c=x>>(2*((x.bit_length()-1)//2))
        return scale(x,1 if c==1 else 5-c)
    def orbit(x):
        z=normalize(x)
        rows=[z]
        t=normalize(apply(T,z))
        while t!=z:
            rows.append(t)
            assert len(rows)<=12
            t=normalize(apply(T,t))
        return tuple(sorted(rows))
    short=set()
    for c in (1,2,3):
        def step(x):
            for _ in range(4):
                x=apply(T,x)
            return x
        ker=kernel([step(1<<j)^scale(1<<j,c) for j in range(24)])
        for k in range(1,1<<len(ker)):
            o=orbit(apply(ker,k))
            if len(o)==4:
                short.add(o)
    assert len(short)==60
    small={o:[outer(x) for x in o] for o in short}
    candidates=set()
    for name in ['12','13','23']:
        for a,b in data('t0_two4_'+name)['candidate_pairs']:
            candidates.add(tuple(sorted((a,b))))
    tested=0
    direct=0
    hit=0
    residual={}
    for a,b in sorted(candidates):
        u,v=orbit(a),orbit(b)
        assert len(u)==len(v)==12 and u!=v
        base={}
        extend(base,[outer(x) for x in u+v])
        need=base.copy()
        extend(need,W)
        d=len(need)-len(base)
        residual[d]=residual.get(d,0)+1
        if d>8:
            continue
        admissible=[]
        for o,rows in small.items():
            span=need.copy()
            extend(span,rows)
            if len(span)-len(need)<=8-d:
                admissible.append(o)
        # Also enumerate all completions directly, bypassing the admissible
        # orbit screen. Each vector is reduced modulo the 24 long terms once.
        pivots=sorted(base,reverse=True)
        def remainder(x):
            for k in pivots:
                c=(x>>(2*k))&3
                if c:
                    x^=scale(base[k],c)
            return x
        reduced={o:[remainder(x) for x in rows] for o,rows in small.items()}
        goal=[remainder(x) for x in W]
        for q,r in combinations(sorted(small),2):
            direct+=1
            tested+=int(q in admissible and r in admissible)
            span={}
            extend(span,reduced[q]+reduced[r])
            size=len(span)
            extend(span,goal)
            if size!=len(span):
                continue
            assert q in admissible and r in admissible
            # Reconstruct a real factor list if the exact span test succeeds.
            independent=[]
            columns=[]
            for x in u+v+q+r:
                z=outer(x)
                try:
                    coords(columns+[z,scale(z,2)])
                except ValueError:
                    continue
                columns.extend([z,scale(z,2)])
                independent.append(x)
            solve=coords(columns)
            coeff=[solve(w) for w in W]
            rows=[(x,x,packed(2,[v>>(2*j)&3 for v in coeff])) for j,x in enumerate(independent)]
            rows=[row for row in rows if row[2]]
            f.verify(2,12,rows)
            from extras import write_terms
            write_terms(f'results/cyclic_a4_hit{hit}.r{len(rows)}.txt',2,12,rows)
            hit+=1
    summary={'distinct_long_candidates':len(candidates),'period_four_orbits':len(short),
             'remaining_slice_dimensions':residual,'individual_pair_tests_after_dimension_filter':tested,
             'direct_completion_tests':direct,'hits':hit}
    Path('results/cyclic_a4_finish.json').write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=='__main__':
    run()
