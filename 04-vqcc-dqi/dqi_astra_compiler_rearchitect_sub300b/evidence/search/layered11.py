# SPDX-License-Identifier: Apache-2.0
"""Bounded SAT searches for small, non-tower, non-cyclic field reciprocals.
The fixed selectors are restrictions of the search. UNKNOWN is not a bound.
The output layer may be any invertible binary combination of the answer.
"""
from pysat.solvers import Cadical195
from itertools import combinations
import time,sys,json
def mul(x,y,poly):
 r=0
 while y:
    if y&1:r^=x
    x<<=1;y>>=1
    if x>=1<<(poly.bit_length()-1):x^=poly
 return r
def solve(n,poly,layers,first,budget,prior=True):
 assert layers[-1]==n and layers[0]==1
 clock=time.monotonic()
 N=1<<n
 yy=[0]+[next(z for z in range(1,N)if mul(i,z,poly)==1)for i in range(1,N)]
 clauses=[];serial=1
 clauses.append([1])
 def var():
    nonlocal serial
    serial+=1
    return serial
 def con(a,b):
    if a==1:return b
    if b==1:return a
    if a==-1 or b==-1:return -1
    if a==b:return a
    if a==-b:return -1
    v=var();clauses.extend([[-v,a],[-v,b],[v,-a,-b]])
    return v
 def plus(a,b):
    if a==1:return -b
    if b==1:return -a
    if a==-1:return b
    if b==-1:return a
    if a==b:return -1
    if a==-b:return 1
    v=var();clauses.extend([[-a,-b,-v],[a,b,-v],[-a,b,v],[a,-b,v]])
    return v
 def lin(rows,coeff):
    h=-1
    for z,b in zip(rows,coeff,strict=True):h=plus(h,con(z,b))
    return h
 def bits(x):return [1 if (x>>i)&1 else -1 for i in range(n)]
 def block(k):return [var()for _ in range(k)]
 signals=[bits(x) for x in range(N)]
 gates=[];last=[]
 for lev,count in enumerate(layers):
    k=len(signals[0]);active=layers[lev-1]
    bank=[[]for _ in range(N)]
    for j in range(count):
        u,v=(block(k),block(k))if lev else (bits(first[0]),bits(first[1]))
        gates.append((u,v))
        if lev and prior:
            # At least one parent from the previous layer. Exchange the
            # two inputs so the first control uses a parent in that layer.
            clauses.append(u[-active:])
            if active==1:clauses.append([-v[-1]])
        if lev==len(layers)-1:
            low=block(k);row=block(n)
            last.append((low,row));clauses.append(row)
        for x in range(N):
            z=con(lin(signals[x],u),lin(signals[x],v))
            bank[x].append(z)
            if lev==len(layers)-1:
                f=lin(signals[x]+bits(yy[x]),low+row)
                clauses.extend([[z,-f],[-z,f]])
    for r,h in zip(signals,bank):r.extend(h)
 # Require that the n independent output functions can all be read.
 for i in range(1,N):
    clauses.append([lin(bits(i),a) for l,a in last])
 with Cadical195(bootstrap_with=clauses) as solver:
    solver.conf_budget(budget)
    res=solver.solve_limited()
    outcome='SAT'if res else'UNSAT'if res is False else'UNKNOWN'
    info=dict(field=n,poly=poly,layers=layers,first=first,previous_layer=prior,ands=sum(layers),
        variables=serial,clauses=len(clauses),budget=budget,outcome=outcome,seconds=time.monotonic()-clock,
        conflicts=solver.accum_stats()['conflicts'])
    if res:
        model={w for w in solver.get_model()if w>0}
        bitmask=lambda a:sum(int((v in model)if v>0 else(-v not in model))<<i for i,v in enumerate(a))
        G=[(bitmask(a),bitmask(b))for a,b in gates]
        Y=[(bitmask(a),bitmask(b))for a,b in last]
        for x in range(N):
            w=x
            for j,(a,b)in enumerate(G):w|=(((a&w).bit_count()&(b&w).bit_count())&1)<<(n+j)
            for j,(a,b)in enumerate(Y):
                assert ((w>>(len(G)+j))&1)==(((a&w).bit_count()^(b&yy[x]).bit_count())&1)
        info.update(gates=G,readout=Y)
    print(json.dumps(info),flush=True)
    return res
if __name__=='__main__':
 # Positive control at degree 3 with two nonlinear layers and three
 # independent final functions. The degree-6 searches use no norm subroutine.
 assert solve(3,11,[1,3],(1,2),10000,False)
 for layout,prior in [([1,2,2,4,6],True),([1,2,3,3,6],True),([1,2,2,2,2,6],False)]:
    for first in [(1,2),(1,4),(1,8),(9,4)]:
        if solve(6,67,layout,first,35000,prior):sys.exit(0)
