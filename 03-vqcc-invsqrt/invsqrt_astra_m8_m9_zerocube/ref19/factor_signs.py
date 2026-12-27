# SPDX-License-Identifier: Apache-2.0
"""Interpolation after peeling a linear selector from a high degree term."""
from resynth import care
from prefix import solve
from logic import factors
from itertools import combinations
from core import *
import json

def solve_nested(name,table):
    n=len(next(iter(table)))
    x=[sum(t[i]<<j for j,t in enumerate(table)) for i in range(n)]
    y=sum(t[0]<<j for j,t in enumerate(table.values()))
    elem=[()]+[(i,) for i in range(n)]+list(combinations(range(n),2))
    basis=[(1<<len(table))-1]+x+[x[i]&x[j] for i,j in elem[n+1:]]
    options=[[]]
    lin=[0]
    for j in range(n):
        options+=[o+[j] for o in options]
        lin+=[u^x[j] for u in lin]
    m=len(elem)
    best=999
    for i,L in enumerate(lin[1:],1):
        for j,K in enumerate(lin[1:],1):
            if j==i:continue
            val=solve(basis+[L&q for q in basis]+[L&K&q for q in basis],y)
            if val is None:continue
            expr=[[t for k,t in enumerate(elem) if val>>(k+m*g)&1] for g in range(3)]
            # A multiple of (1+selector) is zero on the used half.
            # Vary that affine factor to lower the rank of the quadratic.
            for f1 in (False,True):
                for f2 in (False,True):
                    e=[set(z) for z in expr]
                    if f2:e[1]^=e[2]
                    if f1:e[0]^=e[1]
                    if f1: # outer complement also moves K*Q2 into Q0, not quadratic
                        continue
                    a,b=options[i],options[j]
                    selectors=[[a,0],[b,int(f2)]]
                    def opt(terms,ls):
                        val=(len(factors(terms)[1]),len(terms),sorted(terms))
                        for L,inv in ls:
                            current=val[2]
                            for W in options:
                                tt=set(current)
                                if not inv:tt^={(ii,) for ii in W}
                                for ii in L:
                                    for jj in W:
                                        tt^={tuple(sorted({ii,jj}))}
                                val=min(val,(len(factors(tt)[1]),len(tt),sorted(tt)))
                        return val
                    r=[opt(t,selectors[:z]) for z,t in enumerate(e)]
                    ranks=[v[0] for v in r]
                    cost=sum(ranks)+2+.5*ranks[2]
                    if cost<best:
                        best=cost; out=dict(select=selectors,forms=[v[2] for v in r])
                        print(name,cost,ranks,out,flush=True)
                        if best<=5.5:break
    if best<999:(ROOT/'tmp'/f'{name}_nested.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for name,p,table in care():
        if name in ('w23','q19'):solve_nested(name,table)
