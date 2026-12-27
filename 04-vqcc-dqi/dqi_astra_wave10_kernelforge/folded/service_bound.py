# SPDX-License-Identifier: Apache-2.0
"""Exact certificate for computing the existing restoration by separate full-domain subroutines.
No claim for a fused or encoded division. Recheck requires only the Python standard library.
"""
from functools import cache
from pathlib import Path
from math import comb
from fractions import Fraction
import argparse,json,sys
def kr(n,i,j):
    return sum((-1)**h*comb(i,h)*comb(n-i,j-h) for h in range(max(0,i+j-n),min(i,j)+1))
def simple(k,d):
    if k==0:return 0
    n=d+simple(k-1,(d+1)//2)
    while any(sum(comb(n-p,i) for i in range((d-p-1)//2+1))*(1<<k)>1<<(n-p) for p in range(d)):n+=1
    return n
def verify(n,k,d,coeff):
    assert len(coeff)==n and min(coeff)>=0 and all(isinstance(x,int) for x in coeff)
    F=lambda i:sum(a*kr(n,i,j) for j,a in enumerate(coeff,1) if a)
    hi=max(F(i) for i in range(d,n+1))
    return hi<0 and F(0)+((1<<k)-1)*hi<0
def search(n,k,d):
    import numpy as np
    from scipy.optimize import linprog
    import warnings
    from scipy.optimize import OptimizeWarning
    scale=[comb(n,j) for j in range(1,n+1)]
    arr=np.array([[kr(n,i,j)/scale[j-1] for j in range(1,n+1)] for i in range(d,n+1)],dtype='float64')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',OptimizeWarning)
        model=linprog(np.full(n,1./(1<<k)),A_ub=arr,b_ub=np.full(len(arr),-1.),method='highs',
          options=dict(threads=1,primal_feasibility_tolerance=1e-9,dual_feasibility_tolerance=1e-10))
    if not model.success:return None
    y=[max(0,round(Fraction(float(z))*10**42/v)) for z,v in zip(model.x,scale)]
    return y if verify(n,k,d,y) else None
def check_inverse():
    # A GF(64) model in the x^6+x+1 polynomial basis. Every other basis is equivalent.
    def product(x,y):
        u=0
        while y:
            if y&1:u^=x
            y>>=1;x<<=1
            if x&64:x^=67
        return u
    ref=[0]+[next(y for y in range(1,64) if product(x,y)==1) for x in range(1,64)]
    for mask in range(1,64):
        v=[(u&mask).bit_count()%2 for u in ref]
        assert any(v[i]^v[j]^v[i^j] for i in range(1,64) for j in range(1,i))
    return 6
SPECS=[('adjoint',24,24,99),('norm12',12,12,42),('two_scales',24,12,84),('norm6',6,6,15),('four_scales',24,6,60)]
def run(path,find=False):
    proof={} if find else json.loads(path.read_text())
    used=set()
    @cache
    def bound(k,d):
        if not k:return 0
        n=max(simple(k,d),d+bound(k-1,(d+1)//2))
        if d>=3:
            while n<k*d:
                key=f'{n},{k},{d}'
                if find:
                    val=search(n,k,d)
                    if val is None:break
                    proof[key]=val
                if key not in proof:break
                assert verify(n,k,d,proof[key]),key
                used.add(key);n+=1
        return n
    result=[]
    for name,k,d,cost in SPECS:
        v=bound(k,d)
        assert v<=cost
        result.append(dict(block=name,k=k,d=d,charged_static=cost,elementary=simple(k,d),bound=v))
    inv=check_inverse()
    summary=dict(blocks=result,nonlinear_inverse_rank=inv,free_cleanup=True,elementary=sum(r['elementary'] for r in result)+inv,certified_sum=sum(r['bound'] for r in result)+inv,verified_polynomials=len(used))
    assert set(proof)==used
    if find:path.write_text(json.dumps(proof,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
    return summary
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--search',action='store_true')
    ns=parser.parse_args()
    file=Path(__file__).with_name('service_certificates.json')
    result=run(file,ns.search)
    if ns.search:
        file.with_name('service_bound.json').write_text(json.dumps(result,indent=2)+'\n')
    else:assert json.loads(file.with_name('service_bound.json').read_text())==result
