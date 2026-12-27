# SPDX-License-Identifier: Apache-2.0
"""Exact center-cover certificates and prefix-sharing counterexamples on the legal x domain."""
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations
from math import ceil, floor
import json

N=3133452
H=1<<18
FIRST=4*H
LAST=16*H-4
EPS=F(1,1<<24)

def legal_at_least(t):
    # k=0 supplies all integers from FIRST through N. Beyond N all and
    # only the multiples of four are possible. x=n/4 realizes each of them.
    return t if t<=N else 4*((t+3)//4)

def realize(n):
    x=n if n<=N else n//4
    k=(22-x.bit_length())//2
    assert 1<=x<=N and x<<(2*k)==n
    return x

def trace(m,r,grid=False,strict=False):
    first=FIRST
    steps=[]
    for j in range(m):
        if first>LAST:break
        x=realize(first)
        top=first/(1-r)
        if grid:
            c=H*(ceil(top/H)-1 if strict else floor(top/H))
        else:
            c=top
        b=c*(1+r)
        nex=legal_at_least(ceil(b) if strict else floor(b)+1)
        steps.append(dict(first_n=first,x=x,center_or_supremum=str(c),reach_or_supremum=str(b),next_n=nex))
        if nex<=first:return False,steps
        first=nex
    return first>LAST,steps

def optimum(m,grid):
    # Bisection only proposes a candidate. The two exact traces below
    # independently certify that it works and no smaller radius works.
    a,b=F(0),F(2,3)
    for it in range(64):
        v=(a+b)/2
        if trace(m,v,grid)[0]:b=v
        else:a=v
    r=b.limit_denominator(1<<24)
    ok,upper=trace(m,r,grid)
    bad,lower=trace(m,r,grid,True)
    assert a<r<=b and ok and not bad
    n=lower[-1]['next_n']
    assert n<=LAST
    for v in upper:
        c=F(v['center_or_supremum'])
        assert c*(1-r)<=v['first_n']<=c*(1+r)
        if grid:assert c%H==0
    return dict(m=m,grid_step=H if grid else None,radius=str(r),value=float(r),
                closed_cover=upper,strict_bound=lower,uncovered_x=realize(n))

def minimum(r,grid):
    ok,steps=trace(100,r,grid)
    if ok:
        assert not trace(len(steps)-1,r,grid)[0]
    else:
        assert steps[-1]['next_n']<=steps[-1]['first_n']
    return dict(radius=str(r),grid_step=H if grid else None,
                minimum_centers=len(steps) if ok else None,steps=steps)

def coeff(n,B,kind):
    d2=(n-B)**2
    # y=sqrt(2B-n+C)/B and |y sqrt(n)-1| <= EPS. Three sharing models
    # C = const, C = A*d^2, or C = L/n. All inequalities are rational.
    a={'joint':F(1),'reciprocal':F(1,d2),'square':F(n)}[kind]
    return tuple(a*(F(B**2,n)*(1+s*EPS)**2-2*B+n) for s in (-1,1))

def rounded_index(a,drop,near):
    return (a+((1<<(drop-1)) if near else 0))>>drop

def conflict(kind):
    n0=9*H//2
    cases=[n0+1+i*(32 if kind=='reciprocal' else 2) for i in range(8)]
    assert all(realize(n)==n for n in cases)
    rows=[]
    for c in range(1,17):
        B=H*c
        assert len({n<B for n in cases})==1
        # Both tests include the smallest relevant quantization step as
        # well as every coarser binary grid up to the whole 22-bit range.
        # n needs 21 significant bits here. Every |delta| needs at least 17.
        for near in (False,True):
            if kind!='reciprocal':
                assert min(abs(n-B).bit_length() for n in cases)>=17
                for drop in range(5,23):
                    assert len({rounded_index(abs(n-B),drop,near) for n in cases})==1
            if kind!='square':
                assert min(n.bit_length() for n in cases)>=21
                for drop in range(9,23):
                    assert len({rounded_index(n,drop,near) for n in cases})==1
        intervals=[coeff(n,B,kind) for n in cases]
        gaps=[max(a[0],b[0])-min(a[1],b[1]) for a,b in combinations(intervals,2)]
        assert len(gaps)==28 and min(gaps)>0
        rows.append(dict(c=c,B=B,intervals=[[str(l),str(u)] for l,u in intervals],min_gap=str(min(gaps))))
    return dict(model=kind,x=cases,allowed_centers='B=c*2^18 with 1<=c<=16',
                min_required_distinct_centers=len(cases),pairs_checked=len(rows)*28,proof=rows)

def main():
    opt=[optimum(m,g) for m in (1,2,4,8) for g in (False,True)]
    needs=[minimum(F(1,d),g) for d in (8,16) for g in (False,True)]
    proof=[conflict(k) for k in ('joint','reciprocal','square')]
    for x in opt:print(x['m'],x['grid_step'],x['radius'],x['value'])
    for x in needs:print('at',x['radius'],x['grid_step'],x['minimum_centers'])
    print('Disjoint interval pairs',sum(x['pairs_checked'] for x in proof))
    Path('centers_exact.json').write_text(json.dumps(dict(optima=opt,needs=needs,shared_coefficients=proof),indent=2)+'\n',encoding='utf-8')
if __name__=='__main__':main()
