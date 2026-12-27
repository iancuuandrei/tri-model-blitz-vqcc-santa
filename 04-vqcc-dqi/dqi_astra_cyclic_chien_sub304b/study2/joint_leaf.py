# SPDX-License-Identifier: Apache-2.0
"""Exact local inverse-lift obstruction, with all a*b quadratic terms free."""
from itertools import combinations
from field_search import Field,parity,eval_cols,solve_binary
from pysat.solvers import Cadical195
from pathlib import Path
import json
F=Field(2)
def target(x):
    return F.mul(x&3,x>>4)|(F.mul(x>>2&3,x>>4)<<2)
def five(x):
    # Specialized clean-source five-product seed in neon_kernels._build_gf4_group_lift.
    T=[(32^1^12,16^2^4,12),(32^1^8,16^2^12,14),
       (32^3^4,16^1^8,9),(32^3^8,16^1^12,10),(32^2^4,16^3^8,1)]
    a,b=x&3,(x>>2)&3
    r=eval_cols([3,1,12,4],x&15)
    if ((a&1)&(b>>1))^((a>>1)&(b&1)):r^=7
    for u,v,w in T:
        if parity(u&x)&parity(v&x):r^=w
    return r
def projected(fn):
    # Keep all quadratic coefficients except the four a_i b_j products.
    return sum((fn((1<<i)|(1<<j))^fn(1<<i)^fn(1<<j)^fn(0))<<k for k,(i,j) in
               enumerate((i,j) for i,j in combinations(range(6),2) if not(i<2 and 2<=j<4)))
def main():
    assert all(five(x)==target(x) for x in range(64))
    images=[projected(lambda x:parity(target(x)&i)) for i in range(16)]
    assert len(set(images))==16
    available={projected(lambda x:parity(u&x)&parity(v&x)) for u,v in combinations(range(1,64),2)}
    # Four products would form a basis, so every nonzero projected product would
    # itself be one of the 15 nonzero contractions. Enumerate all gate candidates.
    admissible=available.intersection(images[1:])
    assert not admissible
    # Independently encode whether a single product can equal any such contraction.
    with Cadical195() as sat:
        def make_var():
            nonlocal idx
            idx+=1
            return idx
        idx=16
        def and2(a,b):
            c=make_var()
            for row in ([-a,-b,c],[a,-c],[b,-c]):sat.add_clause(row)
            return c
        def xor2(a,b):
            c=make_var()
            for row in ([-a,-b,-c],[a,b,-c],[-a,b,c],[a,-b,c]):sat.add_clause(row)
            return c
        sat.add_clause([13,14,15,16])
        for i,j in combinations(range(6),2):
            if i<2 and 2<=j<4:continue
            u=xor2(and2(1+i,7+j),and2(1+j,7+i))
            t=target((1<<i)|(1<<j))
            for k in range(4):
                if t>>k&1:u=xor2(u,13+k)
            sat.add_clause([-u])
        assert sat.solve()==False
        result=dict(scope="one quadratic layer on (a,b,g) in GF(4), all a_i*b_j and affine terms free",
                    four='UNSAT',stats=sat.accum_stats(),five='verified 64/64',minimum=5,
                    products_enumerated=63*62//2,nonzero_contractions=15,matching_products=0)
    print(result)
    Path('receipts/joint_leaf.json').write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
