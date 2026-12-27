# SPDX-License-Identifier: Apache-2.0
"""Independent CaDiCaL tests for the finite-support cases in pair_extension."""
from span import root,outer,basis,rank,power
from pysat.solvers import Cadical195
from pysat.card import CardEnc,EncType
import json
def solve(dirs,target,d,budget,cap):
    # A selected rank-one generator may have an independent coefficient
    # in every target slice. All unselected coefficients are forced to zero.
    top=len(dirs)
    s=Cadical195()
    for z,_ in basis(target)[0].values():
        coeff=[]
        for i in range(len(dirs)):
            top+=1;coeff.append(top)
            s.add_clause([-top,i+1])
        for j in range(d+1):
            xs=[c for c,u in zip(coeff,dirs) if u>>j&1]
            assert xs
            a=xs[0]
            for b in xs[1:]:
                top+=1;c=top
                for clause in ([a,b,-c],[-a,-b,-c],[-a,b,c],[a,-b,c]):
                    s.add_clause(clause)
                a=c
            s.add_clause([a if z>>j&1 else -a])
    for c in CardEnc.atmost(list(range(1,len(dirs)+1)),budget,top_id=top,encoding=EncType.seqcounter).clauses:
        s.add_clause(c)
    s.conf_budget(cap)
    status=s.solve_limited()
    out=dict(answer={True:'SAT',False:'UNSAT',None:'UNKNOWN'}[status],d=d,h=rank(target),generators=len(dirs),budget=budget,limit=cap,stats=s.accum_stats())
    s.delete()
    return out
def dual_solve(dirs,target,d,budget,cap):
    # A target is in the selected span iff every dual functional that
    # sees the target is hit by one selected generator. At most b
    # generators in (d+1)-space imply >= 2^(d+1-b)-1 nonzero
    # functionals which vanish on all selected generators.
    sel=list(range(1,len(dirs)+1))
    top=len(sel)
    zeros=[]
    with Cadical195() as solver:
        for w in range(1,1<<(d+1)):
            hit=[i for i,g in enumerate(dirs,1) if (g&w).bit_count()&1]
            if any((v&w).bit_count()&1 for v in target):
                solver.add_clause(hit)
            else:
                top+=1
                zeros.append(top)
                for j in hit:solver.add_clause([-top,-j])
        bound=(1<<(d+1-budget))-1
        req=CardEnc.atleast(zeros,bound,top_id=top,encoding=EncType.seqcounter)
        for c in req.clauses:solver.add_clause(c)
        for c in CardEnc.atmost(sel,budget,top_id=req.nv,encoding=EncType.seqcounter).clauses:
            solver.add_clause(c)
        solver.conf_budget(cap)
        status=solver.solve_limited()
        if status:
            chosen=[dirs[v-1] for v in solver.get_model() if 1<=v<=len(sel)]
            assert len(chosen)<=budget and rank(chosen+target)==rank(chosen)
        return dict(answer={True:'SAT',False:'UNSAT',None:'UNKNOWN'}[status],d=d,h=rank(target),generators=len(dirs),budget=budget,limit=cap,stats=solver.accum_stats(),dual_zeros_required=bound)
def main():
    import sys
    dual='--dual' in sys.argv
    dest='pair-sat-dual.jsonl' if dual else 'pair-sat.jsonl'
    t=[tuple(map(int,l.split())) for l in (root/'kernels/seeds/wr0.dat').read_text().splitlines()]
    D,H=basis(outer(a,b) for a,b,w in t);assert not H
    def diff(x):
        r=0
        while x:
            z,m=D[power(x)];r^=m;x^=z
        return r
    groups=[[i for i in range(len(t)) if t[i][1]==b] for b in sorted(set(b for a,b,w in t))]
    with (root/'receipts'/dest).open('w') as f:
        for index,ln in enumerate((root/'receipts/wr-cosets.dat').read_text().splitlines()):
            n,*l=map(int,ln.split())
            if n<5:continue
            a=[outer(i>>12,i&4095) for i in l]
            u=[diff(v^a[0]) for v in a]
            mask=0
            for h in u:mask|=h
            live=[g for g in groups if any(mask>>i&1 for i in g)]
            items=[i for g in live for i in g];d=len(items)
            if d>12:continue
            def compress(v):return sum((v>>j&1)<<i for i,j in enumerate(items))
            dirs=[1<<i for i in range(d)]
            dirs.extend(compress(sum(1<<j for j in g)) for g in live if len(g)==2)
            dirs.extend(compress(v)^(1<<d) for v in u)
            target=[sum((t[i][2]>>j&1)<<k for k,i in enumerate(items)) for j in range(24)]
            if d-rank(target)<=1:continue
            for budget in (d,d-1):
                row=(dual_solve if dual else solve)(dirs,target,d,budget,500000)
                row['index']=index
                print(json.dumps(row),file=f,flush=True)
                print(index,d,budget,row['answer'],row['stats']['conflicts'],flush=True)
                assert row['answer']!=('UNSAT' if budget==d else 'SAT')
if __name__=='__main__':main()