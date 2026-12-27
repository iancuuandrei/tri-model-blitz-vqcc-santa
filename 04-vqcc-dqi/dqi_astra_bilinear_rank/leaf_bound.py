"""Finite check of an obstruction to short GF(8) and GF(16) dot products.

Contract the output by Tr(alpha * -). Each nonzero contraction M_alpha is
invertible, of size 2b. If exactly 2b terms contribute, then U_alpha and
V_alpha (columns are the two binary factors) are square and invertible.
Consequently v_i^T M_alpha^-1 u_i = 1 for every contributing term i.
In fixed trace-dual coordinates this expression is linear in alpha^-1.
An odd GF(2) relation between those inverses is therefore impossible.
"""
from functools import lru_cache
from itertools import combinations_with_replacement
from collections import Counter
import json
from pathlib import Path
import fields as f


def parity(x):
    return x.bit_count() & 1


def obstruction(b,r):
    F=f.sub(b)
    Q=1<<b
    d=2*b
    v=range(1,Q)
    excess=r*(Q//2)-(Q-1)*d
    if excess<0:
        return {'r':r,'excess':excess,'impossible_by_count':True}
    # Coordinates of the contraction alpha in a fixed polynomial basis.
    inv={a:F.index(f.power(F[a],Q-2)) for a in v}
    # w denotes the binary label of a term in the dual coordinates so its
    # coefficient in the contraction a is simply parity(a&w).
    support={w:sum(1<<a for a in v if parity(a&w)) for w in v}
    allmask=(1<<Q)-2

    @lru_cache(None)
    def compatible(mask):
        # A linear functional must equal one on each of the selected inverses.
        return any(all(parity(x&inv[a]) for a in f.bits(mask)) for x in v)

    counts=Counter()
    examples=[]
    for multiset in combinations_with_replacement(v,excess):
        counts['weight_profiles']+=1
        tight=allmask
        for a in multiset:
            tight&=~(1<<a)
        columns=[]
        for w in v:
            # Inverse Walsh transform of wt(a) = d + excess_a, a != 0.
            val=2*(d-excess+2*sum(parity(w&a) for a in multiset))
            if val<0 or val%Q:
                break
            if val:
                columns.append((w,val//Q))
        else:
            assert sum(t for _,t in columns)==r
            counts['integral_column_profiles']+=1
            if any(not compatible(support[w]&tight) for w,t in columns):
                counts['obstructed']+=1
            else:
                counts['unresolved']+=1
                if len(examples)<2:
                    examples.append(columns)
    return dict(b=b,r=r,excess=excess,**counts,unresolved_examples=examples)


if __name__=='__main__':
    report=[obstruction(b,r) for b,r in [(2,5),(3,10),(3,11),(4,14),(4,15),(4,16)]]
    print(json.dumps(report,indent=2))
    Path('results/leaf_obstruction.json').write_text(json.dumps(report,indent=2))
