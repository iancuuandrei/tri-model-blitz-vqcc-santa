# SPDX-License-Identifier: Apache-2.0
"""Search reversible shears before each wrapping phase token.

The four class bits represent only 11 integers. At j+1 the source is
the constant leading digit. Impose no other assumptions on that digit.
"""
from itertools import combinations
from functools import lru_cache
import json
from prefix import solve
from logic import factors
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def truth(j):
    inp=[(k,s) for k in range(11) for s in (0,1) if s or k!=j+1]
    cols=[sum(((k+(s<<4))>>b&1)<<i for i,(k,s) in enumerate(inp)) for b in range(5)]
    return cols,sum((s and (k>j))<<i for i,(k,s) in enumerate(inp)),(1<<len(inp))-1

def search(j):
    cols,y,one=truth(j)
    terms=[()]+[(b,) for b in range(5)]+list(combinations(range(5),2))
    choices=[(None,cols)]
    for target in range(5):
        allowed=[m for m in range(1,32) if not m>>target&1]
        def mask(i):return [a for a in range(5) if i>>a&1]
        def lin(i):
            z=0
            for b in mask(i):z^=cols[b]
            return z
        for a,b in combinations(allowed,2):
            if (a^b)<b:continue
            u=cols[:]
            u[target]^=lin(a)&lin(b)
            choices.append(([target,mask(a),mask(b)],u))
    best=100
    for shear,c in choices:
        v=[one]+c+[c[x]&c[y] for x,y in terms[6:]]
        sol=solve(v,y)
        if sol is None:continue
        kern=[]
        for i,col in enumerate(v):
            a=solve(v[:i],col)
            if a is not None:kern.append(a^(1<<i))
        arr=[sol]
        for a in kern:arr.extend([x^a for x in arr])
        for a in arr:
            ts=[z for i,z in enumerate(terms) if (a>>i)&1]
            price=2*int(shear is not None)+len(factors(ts)[1])
            if price<best:
                best=price;out=dict(cost=price,shear=shear,terms=ts)
        if best<=2:break
    return out if best<100 else None

if __name__=='__main__':
    data=[search(j) for j in range(9)]
    print(data,flush=True)
    (ROOT/'analysis/wrap.json').write_text(json.dumps(data,indent=2)+'\n')
