# SPDX-License-Identifier: Apache-2.0
"""Distance and weight-enumerator obstructions for polarized multiplication."""
from tensor import *
from collections import Counter
import itertools,math
from pysat.solvers import Cadical195
from pysat.card import CardEnc,EncType
def enum():
    # Dimension 12, length 16. A zero parity-check column is excluded by
    # minimum alternating rank four. <=4 equal pairs imply at least 12 distinct columns.
    lines=[(i,j,i^j) for i in range(1,16) for j in range(i+1,16) if i^j>j]
    out={}
    for s in range(12,16):
        cnt=Counter()
        for present in combinations(range(1,16),s):
            a=[0]*16
            for j in present:a[j]=1
            base=sum(a[i]*a[j]*a[k] for i,j,k in lines)
            degrees={i:sum(a[j]*a[i^j] for j in present)//2 for i in present}
            def go(lo,pairs,wt,extra):
                if not extra:
                    cnt[pairs,wt]+=1
                    return
                for pos in range(lo,len(present)):
                    i=present[pos]
                    if pairs+a[i]>4:continue
                    delta=degrees[i]+sum(a[i^j] for j in stack)
                    # Above sum double counts pairs among earlier repeats. Compute
                    # their exact contribution as the three-column incidence.
                    delta-=sum(1 for j,k in combinations(stack,2) if j^k==i)
                    stack.append(i);a[i]+=1
                    go(pos,pairs+a[i]-1,wt+delta,extra-1)
                    a[i]-=1;stack.pop()
            stack=[]
            go(0,0,base,16-s)
        out[s]=dict(histograms=sum(cnt.values()),minimum=min(p+t for p,t in cnt),frontier={p:min(t for k,t in cnt if k==p) for p in set(k for k,t in cnt)})
    return out
def solve_bound():
    # Independent CaDiCaL check for the same obstruction. Break GL(4) symmetry
    # by fixing a basis of present columns; any >=12 distinct nonzero columns span.
    # Label the missing subset up to GL(4). Three missing columns either form a
    # projective line or are linearly independent.
    proof=[]
    for missing in [[],[1],[1,2],[1,2,3],[1,2,4]]:
        supplied=[i for i in range(1,16) if i not in missing]
        extras=16-len(supplied)
        # Each histogram is represented by an extra count per column, with unary encoding.
        bit={};n=0;c=[];small=[]
        for i in supplied:
            for j in range(1,4):
                n+=1;bit[i,j]=n
                if j>=2:
                    small.extend([n]*(j-1))
                    if j>2:c.append([-n,bit[i,j-1]])
        eq=CardEnc.equals([bit[i,j] for i in supplied for j in (2,3)],extras,top_id=n,encoding=EncType.seqcounter)
        c.extend(eq.clauses);n=eq.nv
        for i in supplied:c.append([bit[i,1]])
        def count_prod(t):
            nonlocal n
            n+=1
            c.append([n]+[-u for u in t])
            return n
        # Independent indicators even for the three equal-column pairs of multiplicity 3.
        pairs=[count_prod([s]) for s in small]
        bound=CardEnc.atmost(pairs,4,top_id=n,encoding=EncType.seqcounter)
        n=bound.nv;c.extend(bound.clauses)
        triples=[count_prod([bit[u,w] for u,w in zip((i,j,i^j),q)]) for i in supplied for j in supplied if i<j<i^j and i^j in supplied for q in itertools.product((1,2,3),repeat=3)]
        bound=CardEnc.atmost(pairs+triples,34,top_id=n,encoding=EncType.seqcounter)
        c.extend(bound.clauses)
        with Cadical195(bootstrap_with=c) as solver:
            r=solver.solve()
            assert r is False
            proof.append(dict(missing=missing,status='UNSAT',clauses=len(c),variables=bound.nv,stats=solver.accum_stats()))
    return proof
if __name__=='__main__':
    d=json.loads((ROOT/'mixed.json').read_text())
    hist=stats(d['x'])
    assert hist==stats([(a>>12,b>>12,w) for a,b,w in d['y']])
    h=hist['rank_histogram'];assert hist['span']==12 and min(h)==4 and h[4]==4 and h[4]+h[6]==34
    en=enum()
    assert [en[i]['minimum'] for i in (12,13,14,15)]==[36,41,42,43]
    print(en,flush=True)
    s=solve_bound()
    # Any polarized cross-rank R needs a binary [R,12,>=6] code.
    # Puncturing one position leaves distance >=5.
    r=next(i for i in range(13,40) if 4096*sum(math.comb(i-1,t) for t in range(3))<=2**(i-1))
    print('Hamming bound',r,'x/y fixed witness depth 1',17,'SAT',len(s),'UNSAT')
    (ROOT/'search'/'bound.json').write_text(json.dumps(dict(histogram=hist,enumeration=en,CaDiCaL=s,minimum_fixed_unary_depth1=17,polarized_lower=r),indent=2))
