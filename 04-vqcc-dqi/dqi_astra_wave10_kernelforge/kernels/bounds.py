# SPDX-License-Identifier: Apache-2.0
"""Delsarte distance bounds. Floating point is only used to propose coefficients."""
from math import comb,lcm
from fractions import Fraction
from pathlib import Path
import json
def K(n,j,i):
    return sum((-1)**s*comb(i,s)*comb(n-i,j-s) for s in range(j+1))
def exact(n,d,k,c):
    assert c[0]>0 and min(c)>=0 and len(c)==n+1
    val=[sum(c[j]*K(n,j,i) for j in range(n+1)) for i in range(n+1)]
    assert max(val[d:])<=0 and val[0]<(1<<k)*c[0]
    return dict(n=n,d=d,k=k,coeff=c,F0=val[0],distance_max=max(val[d:]),limit=val[0]//c[0])
def cert(n,d,k):
    import numpy as np
    from scipy.optimize import linprog
    G=[[K(n,j,i)/comb(n,j) for j in range(1,n+1)] for i in range(d,n+1)]
    result=linprog(np.ones(n),A_ub=np.asarray(G),b_ub=-np.ones(n-d+1),bounds=(0,None),method='highs',options={'threads':1,'parallel':False})
    if not result.success or result.fun+1>=(1<<k)-1e-4:return
    q=10**9
    base=lcm(*(comb(n,j) for j in range(n+1)))
    c=[q*base]+[round(y*(q+10000))*base//comb(n,j+1) for j,y in enumerate(result.x)]
    return exact(n,d,k,c)
def run():
    data=[]
    for k,d in ((12,12),(24,11),(24,6),(12,6)):
        for length in range(65,k,-1):
            t=cert(length+(d%2),d+(d%2),k)
            if t:
                print('selection code',k,d,'length>=',length+1,'certificate',t['n'],t['d'],'cap',t['limit'],flush=True)
                t.update(original_d=d,lower_bound=length+1)
                data.append(t);break
    path=Path(__file__).resolve().parents[1]/'receipts/bounds.json'
    path.write_text(json.dumps(data,indent=2)+'\n')
    for item in json.loads(path.read_text()):
        exact(*(item[k] for k in ('n','d','k','coeff')))
if __name__=='__main__':run()