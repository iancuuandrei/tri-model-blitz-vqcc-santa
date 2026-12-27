# SPDX-License-Identifier: Apache-2.0
"""Direct polarized tensor and Boolean multiplicative complexity SAT attempts.

Only a complete basis or truth table certifies a candidate. UNKNOWN is a search limit.
All fields use the Kickmix polynomial basis. Inversion maps 0 to 0.
"""
import json,gc
from random import Random
from pathlib import Path
from pysat.solvers import Cadical195
from field_search import Field,bits,parity,cross,eval_cols,solve_binary
from functools import reduce

class Logic:
    def __init__(self):
        self.s=Cadical195()
        self.n=0
        self.one=self.var()
        self.s.add_clause([self.one])
    def var(self):
        self.n+=1;return self.n
    def vec(self,n):return [self.var() for i in range(n)]
    def val(self,v):return self.one if v else -self.one
    def AND(self,a,b):
        if a==self.one or a==b:return b
        if b==self.one:return a
        if a==-self.one or b==-self.one or a==-b:return -self.one
        c=self.var()
        for t in ([-a,-b,c],[a,-c],[b,-c]):self.s.add_clause(t)
        return c
    def XOR(self,a,b):
        if a==-self.one:return b
        if b==-self.one:return a
        if a==self.one:return -b
        if b==self.one:return -a
        if a==b:return -self.one
        if a==-b:return self.one
        c=self.var()
        for t in ([-a,-b,-c],[a,b,-c],[-a,b,c],[a,-b,c]):self.s.add_clause(t)
        return c
    def total(self,vs):return reduce(self.XOR,vs,-self.one)
    def dot(self,u,v):
        assert len(u)==len(v)
        return self.total(self.AND(a,b) for a,b in zip(u,v))
    def fix(self,v,c):self.s.add_clause([v if c else -v])
    def solve(self,budget):
        self.s.conf_budget(budget)
        ans=self.s.solve_limited()
        if ans:
            m=set(self.s.get_model())
            self.word=lambda xs:sum((v in m)<<i for i,v in enumerate(xs))
        return ans
    def report(self):
        return dict(variables=self.n,clauses_remaining=self.s.nof_clauses(),stats=self.s.accum_stats())

def attempt_tensor(n,k,r,kind,budget):
    f=Field(n);logic=Logic()
    factors=[[logic.vec(n) for _ in range(4)]+[logic.vec(k)] for _ in range(r)]
    def target(i,j):
        if kind=="convolution":return 1<<(i+j)
        z=f.mul(1<<i,1<<j)
        if kind=="wronskian":z|=f.mul(1<<i,f.mul(1<<j,1<<j))<<n
        return z
    rng=Random(n+k+r)
    pairs=[(i,j) for i in range(n) for j in range(n)]
    rng.shuffle(pairs)
    used=set()
    def add(ij):
        i,j=ij;z=target(i,j)
        used.add(ij)
        x=[logic.XOR(logic.AND(a[i],d[j]),logic.AND(c[i],b[j])) for a,b,c,d,w in factors]
        for t in range(k):
            logic.fix(logic.dot(x,[v[4][t] for v in factors]),(z>>t)&1)
    # Use a full basis at 12 bits. At 24 bits add failing pairs in a bounded CEGAR loop.
    for ij in pairs[:(n*n if n==12 else 64)]:add(ij)
    result=dict(kind=kind,n=n,outputs=k,rank=r,scope='all factor masks and weights free',budget_per_round=budget)
    for it in range(5):
        val=logic.solve(budget)
        if val==False:
            result.update(status="UNSAT");break
        if val is None:
            result.update(status="UNKNOWN");break
        terms=[[logic.word(u) for u in g] for g in factors]
        bad=[(i,j) for i,j in pairs if cross(terms,1<<i,1<<j)!=target(i,j)]
        assert used.isdisjoint(bad)
        if not bad:
            result.update(status="SAT",terms=terms);break
        if it==4:result.update(status="refinement limit");break
        for ij in bad[:16]:add(ij)
    result.update(logic.report(),basis_pairs_encoded=len(used),basis_total=n*n)
    logic.s.delete()
    return result

def feasible_slp(n,r,budget):
    # For F(0)=0 every XOR-AND program can be normalized to have no constants
    # by representing each gate by its value XOR its value at zero. The difference
    # in any product is affine in earlier gates and hence free in this model.
    ff=Field(n);logic=Logic()
    factors=[(logic.vec(n+i),logic.vec(n+i)) for i in range(r)]
    outputs=[logic.vec(n+r) for _ in range(n)]
    samples=set()
    def target(x):return ff.pow(x,(1<<n)-2)
    def add(x):
        if x in samples:return
        samples.add(x)
        row=[logic.val(x>>i&1) for i in range(n)]
        for a,b in factors:row.append(logic.AND(logic.dot(a,row),logic.dot(b,row)))
        y=target(x)
        for i,col in enumerate(outputs):logic.fix(logic.dot(col,row),(y>>i)&1)
    rng=Random(n+r)
    # Enforce genuinely nonlinear behavior for a full small subspace, along
    # with a sample of the other directions. Solver resource use is bounded.
    for x in range(1,16 if n==12 else 8):add(x)
    for i in range(8 if n==12 else 4):add(rng.randrange(1,1<<n))
    result=dict(kind='inverse0',n=n,ands=r,scope='all XOR-AND straight line programs with free affine output; no workspace constraint',budget_per_round=budget)
    for it in range(4):
        ans=logic.solve(budget)
        if ans==False:
            result.update(status='UNSAT');break
        if ans is None:
            result.update(status='UNKNOWN');break
        gates=[(logic.word(a),logic.word(b)) for a,b in factors]
        out=[logic.word(a) for a in outputs]
        def eval_slp(x):
            for k,(u,v) in enumerate(gates):x|=(parity(x&u)&parity(x&v))<<(n+k)
            return sum(parity(x&m)<<j for j,m in enumerate(out))
        assert all(eval_slp(x)==target(x) for x in samples)
        bad=[]
        for x in range(1<<n):
            if eval_slp(x)!=target(x):bad.append(x)
            if len(bad)==4:break
        if not bad:
            result.update(status='SAT',gates=gates,outputs=out);break
        if it==3:result.update(status='refinement limit');break
        for x in bad:add(x)
    result.update(logic.report(),encoded_input_count=len(samples),domain_size=1<<n)
    logic.s.delete()
    return result

if __name__=="__main__":
    log=[]
    for args in [(12,12,24,'multiplication'),(12,24,49,'wronskian'),(24,24,54,'multiplication'),
                 (12,23,27,'convolution'),(24,47,67,'convolution'),(12,58),(24,170)]:
        row=attempt_tensor(*args,2000) if len(args)==4 else feasible_slp(*args,1500)
        log.append(row)
        print(row,flush=True)
        Path('receipts/direct_sat.json').write_text(json.dumps(log,indent=2))
        gc.collect()
