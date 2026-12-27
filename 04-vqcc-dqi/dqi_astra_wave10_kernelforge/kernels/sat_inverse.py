# SPDX-License-Identifier: Apache-2.0
"""Bounded CaDiCaL search for all-depth XOR/AND formulas, without a tower.
No small-register or phase assumptions are made by this forward search.
A SAT answer would still require scheduling and reversible qualification.
"""
from pysat.solvers import Cadical195
from itertools import product
from pathlib import Path
import json
def mul(x,y,n):
    r=0
    while y:
        if y&1:r^=x
        x<<=1;y>>=1
        if x>>n:x^={3:11,6:67}[n]
    return r
def inv(x,n):return next((i for i in range(1<<n) if mul(x,i,n)==1),0)
class Sat:
    def __init__(self):
        self.s=Cadical195();self.n=0;self.false=self.var();self.s.add_clause([-self.false])
    def var(self):self.n+=1;return self.n
    def times(self,a,b):
        if a==self.false or b==self.false:return self.false
        if a==-self.false:return b
        if b==-self.false:return a
        t=self.var()
        for c in ([-t,a],[-t,b],[t,-a,-b]):self.s.add_clause(c)
        return t
    def xor(self,a,b):
        if a==self.false:return b
        if b==self.false:return a
        t=self.var()
        for c in ([a,b,-t],[-a,-b,-t],[a,-b,t],[-a,b,t]):self.s.add_clause(c)
        return t
    def lin(self,controls,values):
        r=self.false
        for a,b in zip(controls,values,strict=True):r=self.xor(r,self.times(a,b))
        return r
def solve(n,count,first=None,limit=50000):
    sat=Sat();s=sat.s
    gates=[]
    for i in range(count):
        u,v=[[sat.var() for _ in range(i+n)] for j in range(2)]
        if i==0 and first is not None:
            for a,x in zip((u,v),first):
                for k,l in enumerate(a):s.add_clause([l if x>>k&1 else -l])
        # Without loss require independent inputs and the reduced echelon
        # representative of their two-plane. Other representatives differ
        # by a known affine function at that gate.
        s.add_clause(u);s.add_clause(v)
        for k in range(i+n):
            s.add_clause(u[:k]+[-v[k]])
            s.add_clause(v[:k]+[-v[k],-u[k]])
        gates.append((u,v))
    outs=[[sat.var() for _ in range(n+count)] for j in range(n)]
    for x in range(1,1<<n):
        y=inv(x,n);q=[-sat.false if x>>k&1 else sat.false for k in range(n)]
        for a,b in gates:q.append(sat.times(sat.lin(a,q),sat.lin(b,q)))
        for j,c in enumerate(outs):
            bit=sat.lin(c,q)
            s.add_clause([bit if y>>j&1 else -bit])
    size=s.nof_clauses()
    s.conf_budget(limit)
    answer=s.solve_limited()
    result=dict(n=n,gates=count,first=first,limit=limit,clauses=size,variables=sat.n,answer={True:'SAT',False:'UNSAT',None:'UNKNOWN'}[answer],stats=s.accum_stats())
    if answer:
        model=set(s.get_model())
        def mask(q):return sum(1<<i for i,c in enumerate(q) if c in model)
        terms=[(mask(a),mask(b)) for a,b in gates];weights=[mask(c) for c in outs]
        for x in range(1<<n):
            v=x
            for i,(a,b) in enumerate(terms):v|=((v&a).bit_count()&(v&b).bit_count()&1)<<(n+i)
            assert sum(((v&w).bit_count()&1)<<j for j,w in enumerate(weights))==inv(x,n)
        result.update(terms=terms,weights=weights)
    s.delete()
    return result
if __name__=='__main__':
    dest=Path(__file__).resolve().parents[1]/'receipts/sat.jsonl'
    with dest.open('w') as f:
        for n,k,first in [(3,2,None),(3,3,None)]+[(6,k,u) for k,u in product((14,15),(None,(1,8),(1,2),(5,24)))]:
            row=solve(n,k,first)
            print(json.dumps(row),file=f,flush=True)
            print(row,flush=True)
            if n==3:assert row['answer']==('SAT' if k==3 else 'UNSAT')
            elif row['answer']=='SAT':break