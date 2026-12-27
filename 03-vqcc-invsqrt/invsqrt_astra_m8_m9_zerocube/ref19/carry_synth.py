# SPDX-License-Identifier: Apache-2.0
"""Truth-table synthesis for the in-place correction."""
from h1 import tables
from decisions import synth
import itertools,json
from pathlib import Path
import numpy as np
from logic import factors
from prefix import compact, solve
ROOT=Path(__file__).resolve().parent

def factorization(xx,y):
    r=compact(xx,y)
    if r is None:return
    data,z,one=r
    keys=[()]+[(i,) for i in range(len(data))]+list(itertools.combinations(range(len(data)),2))
    ans=solve([one]+data+[data[i]&data[j] for i,j in keys[1+len(data):]],z)
    if ans is not None:
        terms=[k for j,k in enumerate(keys) if ans>>j&1]
        l,prod=factors(terms)
        return len(prod),terms

def cofactor():
    t=tables()[0]
    idx=np.flatnonzero(t!=-99)
    x=[idx>>i&1 for i in range(7)]
    y=t[idx]&1
    best=100
    for bits in itertools.combinations(range(7),2):
        others=[j for j in range(7) if j not in bits]
        vals=x[bits[0]]+2*x[bits[1]]
        branches=[]
        cost=0
        for v in range(4):
            sel=vals==v
            dy=y[sel]
            dx=[x[j][sel] for j in others]
            f=factorization(dx,dy)
            if f:
                k,terms=f
                item=dict(terms=terms,cost=k)
            else:
                for k,internal in [(2,1),(3,2),(4,2)]:
                    p=synth(dx,dy,k,limit=9000,internal=internal)
                    if p:break
                if not p:break
                item=dict(program=p,cost=k)
            cost+=2+item['cost']+max(0,item['cost']-1 if 'program' in item else 0)
            branches.append(item)
        if len(branches)==4 and cost<best:
            print(cost,bits,branches,flush=True)
            out=dict(bits=bits,other=others,branches=branches)
            (ROOT/'analysis/carry_cofactor.json').write_text(json.dumps(out,indent=2)+'\n')
            best=cost
if __name__=='__main__':cofactor()
