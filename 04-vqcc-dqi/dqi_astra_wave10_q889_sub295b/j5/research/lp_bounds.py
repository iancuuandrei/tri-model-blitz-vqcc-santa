# SPDX-License-Identifier: Apache-2.0
"""Search for Delsarte inequalities on shortened codes, then verify using integers.
SciPy proposes weights. It has no role in the validity of the proof.
"""
import json,sys,math,os
from functools import cache
from pathlib import Path
from math import comb
from code_bounds import bound
from fractions import Fraction
ROOT=Path(__file__).parent/'results'
@cache
def kraw(n,t):
    v=[1,n-2*t]
    for j in range(1,n):v.append(((n-2*t)*v[-1]-(n-j+1)*v[-2])//(j+1))
    return v
def check(c):
    r,k,d,short=c['r'],c['k'],c['d'],c['short']
    n=r-short
    assert 0<=short<k<=r
    terms=[(int(i),int(v)) for i,v in c['coefficients']]
    assert all(0<=i<=n and v>=0 for i,v in terms)
    def f(t):
        values=kraw(n,t)
        return sum(values[i]*x for i,x in terms)
    assert all(f(i)<=0 for i in range(d,n+1))
    den=sum(v for i,v in terms if i==0)
    assert den>0 and f(0)<den*(1<<(k-short))
    return True
def attempt(r,k,d,short):
    from scipy.optimize import linprog
    n=r-short
    counts=kraw(n,0)
    def normalized(t):return [z/counts[i]for i,z in enumerate(kraw(n,t)) if i]
    res=linprog([1.0]*n,A_ub=[normalized(t) for t in range(d,n+1)],b_ub=[-1.0]*(n-d+1),method='highs',options={'threads':1,'time_limit':4.0,'presolve':True})
    if not res.success or 1+res.fun>=1<<(k-short):return None
    scale=10**12
    vals={j:round(x*scale) for j,x in enumerate(res.x,1) if x>0}
    l=math.lcm(*(counts[i]for i in vals))
    coeff=[(i,x*(l//counts[i]))for i,x in vals.items()]
    a0=-max(sum(kraw(n,t)[i]*v for i,v in coeff)for t in range(d,n+1))
    if a0<=0 or a0+sum(counts[i]*v for i,v in coeff)>=a0*(1<<(k-short)):return None
    c=dict(r=r,k=k,d=d,short=short,coefficients=[(0,a0)]+coeff)
    assert check(c)
    return c
def improve(k,d):
    r=bound(k,d)['lower']
    last=None
    for keep in sorted(set(min(k,x) for x in (11,16,19,21,24,26,28,30,32,34,36,38))):
        while True:
            cand=attempt(r,k,d,k-keep)
            if not cand:break
            last=cand
            r+=1
    return {'lower':r,'certificate':last}
def main():
    p=ROOT/'lp.json'
    if '--search' in sys.argv:
        import warnings
        from scipy.optimize import OptimizeWarning
        warnings.simplefilter('ignore',OptimizeWarning)
        data={}
        for name,c in json.loads((ROOT/'bounds.json').read_text()).items():
            if c['k']<20:continue
            rec=improve(c['k'],c['d'])
            print(name,c['lower'],rec['lower'],flush=True)
            data[name]=rec
            p.write_text(json.dumps(data,indent=2)+'\n')
    b=json.loads((ROOT/'bounds.json').read_text())
    for name,e in json.loads(p.read_text()).items():
        c=e['certificate'];old=b[name]
        if c:
            assert c['k']==old['k'] and c['d']==old['d'] and e['lower']==c['r']+1
            assert check(c)
        else:assert old['lower']==e['lower']
        print(name,'checked',e['lower'])
if __name__=='__main__':main()
