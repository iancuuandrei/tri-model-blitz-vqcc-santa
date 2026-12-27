"""Exact local all-depth exclusion tests on actual 166-term source masks.
These test isolated additive submaps. No other paid primitive is exposed.
"""
import safety
from aligned68 import *
from itertools import product
from functools import reduce
from operator import xor
from pathlib import Path
import math
def real(path):
    return [tuple(map(int,l.split()))for l in path.read_text().splitlines()]
def polar(T,bits):
    return [reduce(xor,(v for j,(u,v,w) in enumerate(T)if u>>i&1 and bits>>j&1),0)for i in range(24)]
def combinations_orthogonal(T):
    # Row space of the output coefficient matrix on the local basis.
    B=[]
    for j in range(48):
        x=sum(((w>>j)&1)<<i for i,(_,_,w)in enumerate(T))
        if rank(B+[x])>len(B):B.append(x)
    return B
def space(L):
    x=[0]
    for v in L:x+= [i^v for i in x]
    return x
def test_leaf(T):
    B=combinations_orthogonal(T)
    rr=Counter(rank(polar(T,x)) for x in space(B) if x)
    return len(B),min(rr)
def fieldrank(masks,delta=2048):
    a,b=masks
    return F.mul(a&4095,b>>12)!=F.mul(b&4095,a>>12)
def scan():
    seed=load_terms()
    parts=pieces(seed)[:8]
    small=[list(range(124+i*6,130+i*6)) for i in range(7)]
    records=rowdata();assert len(records)==360
    seen={};sites=Counter();ids=Counter()
    for r in records:
        a,j,kind=[r[i]for i in ('a','j','kind')]
        k=f'{a}-{j}-{kind}'
        T=real(Path('aligned_terms',k+'.txt'));assert len(T)==166
        assert fieldrank((r['A']^r['C'],r['B']^r['D'])) and fieldrank((r['U'],r['V']))
        assert sc(r['B'],r['r'])==r['C']
        assert all(w&0xffffff and not w>>24 for l,b,w in T[124:])
        assert all((u and v and w) for u,v,w in T)
        ids[k]+=1
        # The two diagonal input spaces have independent full ranks on both sides.
        assert rank(t[0]for t in T[:124])==rank(t[1]for t in T[:124])==24
        key=(a,-1 if kind=='A' else j)
        if key in seen:
            assert seen[key]==T
            sites[key]+=1
            continue
        for offset in (0,62):
            for J in parts:
                ts=[T[i+offset]for i in J]
                assert test_leaf(ts)==(len(ts)-1,2)
        for J in small:assert test_leaf([T[i]for i in J])==(3,3)
        seen[key]=T
        sites[key]+=1
    assert len(seen)==105 and len(ids)==180 and all(v==2 for v in ids.values())
    results=Counter();miss=[]
    for key,T in seen.items():
        P=[[T[i]for i in J] for J in parts]
        Q=[[T[62+i]for i in J] for J in parts]
        R=[[T[i]for i in J] for J in small]
        def xyz(S):return tuple([v for v in L]for L in zip(*S))
        P=[xyz(t)for t in P];Q=[xyz(t)for t in Q]
        R1=[xyz(t)for t in R]
        R2=[xyz(i+j) for i,j in combinations(R,2)]
        for ip,iq in product(range(len(P)),range(len(Q))):
            p,q=P[ip],Q[iq]
            A,B,C=[a+b for a,b in zip(p,q)]
            # Every pair has no mixed output dependence and no shared input.
            assert rank(A)==rank(B)==6 and rank(C)==len(C)-2
            results['diagonal_pairs_closed_save1']+=sites[key]
            for reps,r in [(1,R1),(2,R2)]:
                for ir,(x,y,z) in enumerate(r):
                    lrank=rank(A+x);rrank=rank(B+y);wrank=rank(C+z)
                    gap=len(C)+len(z)-wrank
                    ind=(lrank==rrank==6+3*reps)
                    # <8 slack: impossible by nonlinear dimension. At equality all
                    # gates are quadratic, so must generate the space by rank-two directions.
                    if gap<8 and ind:label='independent_dimension'
                    elif gap==8 and ind:label='independent_saturated'
                    elif gap<8 or gap==8:
                        # Verify products independent even if input spaces intersect.
                        mat=[sum(v<< (24*j) for j in range(24) if u>>j&1) for u,v in zip(A+x,B+y)]
                        if rank(mat)!=len(mat):label='undecided'
                        elif gap<8:label='matrix_dimension'
                        elif lrank==6+3*reps or rrank==6+3*reps:
                            # One side alone suffices: the combined matrix rank
                            # is at least the rank of each of its components.
                            label='matrix_saturated'
                        else:label='undecided'
                    else:label='undecided'
                    if label=='undecided':
                        miss.append(dict(key=key,count=sites[key],indices=[ip,iq,ir],ranks=[lrank,rrank,wrank],group_sizes=[len(p[2]),len(q[2]),len(z)]))
                    results[f'{reps}R_gap{gap}_{label}']+=sites[key]
    print(results,flush=True)
    obj=dict(rare=miss,groups=parts,cross=small,templates=len(seen),physical_calls=sum(sites.values()),counts=results)
    Path('blocks.json').write_text(json.dumps(obj,indent=2)+'\n')
if __name__=='__main__':scan()
