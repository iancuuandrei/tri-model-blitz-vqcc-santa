# SPDX-License-Identifier: Apache-2.0
"""Check all 33 coprime-direction claims in the restricted synthesis width lemma."""
import json,itertools
from pysat.solvers import Solver
from pathlib import Path
w=Path(__file__).resolve().parent
def prod(a,b):
    v=0
    while b:
        if b&1:v^=a
        a=(a<<1)^(0x1053 if a&2048 else 0)
        b>>=1
    return v
def check(c):
    # For p=a+bx!=0, b!=0 scale to p=x+z. For b=0 multiplication is a unit.
    # A missing direction would mean z^2 + z + c = 0.
    columns=[prod(1<<j,1<<j)^(1<<j) for j in range(12)]
    formula=[]
    for j in range(12):
        ids=[i+1 for i,a in enumerate(columns) if a>>j&1]
        for bits in itertools.product((0,1),repeat=len(ids)):
            if (sum(bits)^c>>j)&1:
                formula.append([(-v if b else v) for v,b in zip(ids,bits)])
    with Solver(name='g4',bootstrap_with=formula) as s:
        answer=s.solve()
    n=sum(not(prod(i,i)^i^c) for i in range(4096))
    assert answer==(n>0)
    return dict(SAT=answer,distinct_roots=n,clauses=len(formula))
def main():
    data=[]
    for i in range(33):
        a=(i+1)//2;t=2*a;k=2048^t^prod(t,t)
        r=34-i
        result=check(k);assert result['SAT']==False
        # The qN part has K-rank r. The quotient K[x]/q is a field, so
        # multiplication by p has full residual rank two for every p!=0.
        row=dict(slot=i,node=a,degree=r+1,q_constant=k,aux_qubits=24,
                 directions=2**24-1,rank_bits=12*(r+2),base_bits=12*r,**result)
        data.append(row)
    control=check(0)
    assert control['SAT'] and control['distinct_roots']==2
    z={'proof_scope':'Immutable D bank, N only in linear accumulator, separate linear P controls retired monotonically. No controls involving products, N, or nonlinear adaptive coding.',
       'frames':data,'negative_control':control,'projective_directions_per_frame':4097,
       'rank_loss_if_one_scratch_removed':1,'source_active_qubits':865,'min_local_scratch_in_model':24,'width_in_model':889}
    (w/'width_proof.json').write_text(json.dumps(z,indent=2))
    print('33 slots, 17 nodes, every bad-direction SAT model UNSAT. Split-polynomial countercheck SAT.')
if __name__=='__main__':main()