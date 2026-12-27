# SPDX-License-Identifier: Apache-2.0
"""Fit the top digit correction by integer combinations of simple Boolean signals."""
from curvefit import *
from itertools import combinations
def fitcurve(f,g,half,cb,extra):
    from ortools.sat.python import cp_model
    t=np.arange(-2048,2048)
    lo,hi=bounds(f,g); sq=square(t,half);lo-=sq;hi-=sq
    L=lo.reshape(1<<cb,-1).max(1);H=hi.reshape(1<<cb,-1).min(1)
    X=np.arange(1<<cb)
    M=np.bitwise_count((X[:,None]+(1<<(cb-1)))&X[None,:])&1
    M[:,0]=1
    features=[list(map(int,z)) for z in M.T]
    if extra:
        for i,j in combinations(range(cb),2):features.append([int((k>>i)&(k>>j)&1) for k in (X+(1<<(cb-1)))])
    S=cp_model.CpModel()
    co=[S.new_int_var(-80,80,f'b{i}') for i in range(len(features))]
    for j in X:
        out=sum(z for z,h in zip(co,features) if h[j])
        S.add(out>=int(L[j]));S.add(out<=int(H[j]))
    size=[]
    for i,b in enumerate(co):
        use=S.new_bool_var(f'u{i}')
        S.add(b==0).only_enforce_if(use.Not())
        size.append(use*(4 if i>=32 else 1))
    S.minimize(sum(size))
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.max_deterministic_time=1.5
    status=solver.solve(S)
    print(f,g,half,cb,extra,solver.status_name(status),flush=True)
    if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        b=[solver.value(z) for z in co];print(b,flush=True)
        return b
if __name__=='__main__':
    for extra in (False,True):fitcurve(5,1,1,5,extra)

