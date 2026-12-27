# SPDX-License-Identifier: Apache-2.0
"""Select the least crowded bit columns among a finite family of cubic fits."""
from curvefit import bounds,square
from curve import formula
import numpy as np
from ortools.sat.python import cp_model
def solve():
    t=np.arange(-2048,2048)
    lo,hi=bounds(5,1)
    sq=square(t,1)
    L=(lo-sq).reshape(32,-1).max(1);H=(hi-sq).reshape(32,-1).min(1)
    X=np.arange(32)
    M=np.bitwise_count((X[:,None]+16)&X[None,:])&1
    M[:,0]=1
    S=cp_model.CpModel()
    b=[S.new_int_var(-80,80,f'b{i}') for i in range(32)]
    for j in X:
        out=sum(z for z,h in zip(b,M[j]) if h)
        S.add(out>=int(L[j]));S.add(out<=int(H[j]))
    d=formula((0,)*32)
    count=[sum(1 for m,a in d.items() if m%128 and abs(a)>>k&1) for k in range(10)]
    for i in range(1,32):
        base=d.get(i<<7,0)
        vals=[[a]+[(abs(base+a)>>k)&1 for k in range(10)] for a in range(-48,49)]
        v=[S.new_bool_var(f'u{i}_{k}') for k in range(10)]
        S.add_allowed_assignments([b[i]]+v,vals)
        for k,r in enumerate(v):count[k]=count[k]+r
    turns=S.new_int_var(0,40,'turns')
    for n in count[1:]:S.add(turns>=n)
    S.add(turns*2>=count[0])
    S.minimize(500*turns+12*count[1]+4*count[2]+sum(count))
    solver=cp_model.CpSolver()
    solver.parameters.num_search_workers=1
    solver.parameters.max_deterministic_time=4
    status=solver.solve(S)
    print(solver.status_name(status),flush=True)
    if status in (cp_model.OPTIMAL,cp_model.FEASIBLE):
        b=tuple(solver.value(z) for z in b)
        print(b,[solver.value(z) for z in count],flush=True);return b
if __name__=='__main__':solve()

