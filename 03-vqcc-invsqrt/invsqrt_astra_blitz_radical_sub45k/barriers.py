# SPDX-License-Identifier: Apache-2.0
"""Exact finite-domain obstructions for specific, explicitly stated ansatzes."""
import exact as X
import numpy as np
from math import isqrt, log2, pi
import json
from pathlib import Path
from scipy.optimize import linprog
def fwht(v):
    u=v.copy()
    h=1
    while h<len(u):
        a=u.reshape(-1,h*2)
        b=a[:,:h].copy()
        a[:,:h]=b+a[:,h:]
        a[:,h:]=b-a[:,h:]
        h*=2
    return u
def lead(m,tol):
    # k={2,3,4,5} is the affine plane 010 xor a*001 xor b*110.
    trials=[]
    for k in (2,3,4,5):
        for j in range(1<<m):
            y=(1<<m)+j
            unit=1<<(10-m)
            x=(((y+1)*unit)**2-1)>>(2*k)
            assert x<=X.N and ((isqrt(x<<(2*k)))//unit)==y
            c=(2*y+1)<<(9-m)
            val=(((1<<(65+k))//c)+1)//2
            trials.append((x,val,int(tol[x-1])))
    # For missing character, the signed sum of all phase values is 0 mod 1/8.
    # Python object integers keep this valid even where the sum overflows 64 bits.
    f=fwht(np.array([t[1] for t in trials],dtype=object))
    distance=np.array([min(int(t)%(1<<61),(-int(t))%(1<<61)) for t in f],dtype='i8')
    budget=sum(t[2]+2 for t in trials)
    needed=int((distance[1:]>budget).sum())
    mincharge=needed*(.56*log2((1<<64)*needed/(pi*int(tol[-1])))+5.3)/4
    return dict(m=m,plane=[2,3,4,5],witnesses=len(trials),sum_tolerance_plus_rounding=budget,
                mandatory_nonconstant=needed,min_nonconstant_distance=int(distance[1:].min()),
                min_rotation_charge=mincharge,score_floor_Q22=22*mincharge,score_floor_Q30=30*mincharge)
def positional(target,tol,b):
    # Consecutive exact dyadic rounding collisions. Any fit using those
    # columns (including arbitrarily chosen real weights) has the same value.
    w=(target+np.uint64(1<<(63-b)))>>np.uint64(64-b)
    gap=(target[:-1]-target[1:]).view('i8')
    bad=(w[:-1]==w[1:])&(gap>tol[:-1]+tol[1:])
    count=int(bad.sum())
    if not count:return dict(bits=b,collisions=0)
    i=int(np.flatnonzero(bad)[-1])
    rhs=[int(tol[i])/X.S,(int(tol[i+1])-int(gap[i]))/X.S]
    # common prediction = target[i]+p, p+m <= tol_i, -p+m<=tol_i, p+m<=tol[i+1]-gap
    lp=linprog([0,-1],A_ub=[[1,1],[-1,1],[1,1],[-1,1]],
               b_ub=[rhs[0],rhs[0],rhs[1],(int(tol[i+1])+int(gap[i]))/X.S],bounds=(None,None))
    assert lp.success and lp.x[-1]<0
    return dict(bits=b,collisions=count,x=i+1,x_next=i+2,code=int(w[i]),gap=int(gap[i]),
                sum_tolerance=int(tol[i]+tol[i+1]),lp_margin_upper_units=float(lp.x[-1]*X.S))
if __name__=='__main__':
    target,tol=X.reference()
    result=dict(A=[lead(m,tol) for m in (7,8)],D=[positional(target,tol,b) for b in (30,31,32,33,34)])
    print(json.dumps(result,indent=2))
    Path('barriers.json').write_text(json.dumps(result,indent=2))
