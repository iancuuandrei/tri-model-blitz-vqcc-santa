from tmp.satkit import *
from searchdigits import sample
import numpy as np
from pathlib import Path
from program import CP
def tryfit(name,ns,y,gs,internal,limit):
    x=[b[m] for m in ns]
    nt=len(x)
    pats={tuple(map(int,p[:-1])): (int(p[-1]),) for p in np.unique(np.stack(x+[y],1),axis=0)}
    assert len(pats)==len(np.unique(np.stack(x+[y],1),axis=0))
    cls,coef=encode(pats,nt,1,gs)
    for i in range(internal,gs):
        for j in range(i+1,gs):
            for lr in ('L','R'):cls.append([-coef[j,lr,nt+i]])
    now=time.time()
    with Solver(name='cadical195',bootstrap_with=cls) as s:
        s.conf_budget(limit)
        r=s.solve_limited()
        print(name,gs,internal,r,time.time()-now,flush=True)
        if r:
            p=extract(set(l for l in s.get_model() if l>0),coef,nt,1,gs)
            p.update(inputs=ns)
            assert all(evaluate(p,nt,k)==v for k,v in pats.items())
            print(p,flush=True)
            print(CP.schedule_acc(p,nt,3),flush=True)
            return p
b=sample()
for tag,ns,out,jobs in [
    ('W21','v6 v5 v4 v3 v2 v1 v0 w20','w21',[(9,3,20000),(10,4,30000),(9,7,50000)]),
    ('W22','v6 v5 v4 v3 v2 v1 w21','w22',[(6,2,50000),(7,2,30000)]),
    ('H3','v2 w20 w21 w22 w23 w24 w25','v3',[(6,2,30000),(7,2,40000)])]:
    for k,i,n in jobs:
        p=tryfit(tag,ns.split(),b[out],k,i,n)
        if p:break
