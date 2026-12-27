# SPDX-License-Identifier: Apache-2.0
"""Synthesize differential controls on the 24-bit division field."""
import json
from itertools import product
import numpy as np
from prefix import states
from vendor.invsqrt_fk_minand_sb import encode, extract, evaluate, Solver
from pathlib import Path
ROOT=Path(__file__).resolve().parent


def samples():
    # Reduced truth rows over every possible high limb, including both ends.
    # A decision t reads only U[19:t+1] and sign, since all earlier
    # subtractions are divisible by 2**(t+1).
    v=np.repeat(np.arange(128,dtype=np.int64),64)
    d=257+2*v
    u=np.tile(np.arange(-32,32,dtype=np.int64)<<14,128)
    sel=(u<=(1<<27)//(d-1)+16)&(u+16383>=-(1<<27)//(d+1)-16)
    v,d,u=v[sel],d[sel],u[sel]
    acc=(1<<27)+u
    signals={'v'+str(j):v>>j&1 for j in range(7)}
    for t in range(18,8,-1):
        s=(acc<0).astype(np.int64)
        signals['s'+str(t)]=s
        signals['r'+str(t)]=acc>>23&1
        signals['a'+str(t)]=acc>>22&1
        acc-=(1-2*s)*(d<<t)
    return signals


def synth(inputs, result, k, limit=50000, internal=None, seed='cadical195'):
    a = np.unique(np.stack(inputs+[result],axis=1),axis=0)
    pats={tuple(map(int,x[:-1])):(int(x[-1]),) for x in a}
    if len(pats)!=len(a): return
    n=len(inputs)
    clauses,coef=encode(pats,n,1,k)
    if internal is not None:
        for i in range(internal,k):
            for j in range(i+1,k):
                for f in 'LR': clauses.append([-coef[j,f,n+i]])
    with Solver(name=seed,bootstrap_with=clauses) as so:
        if limit is None:
            ok=so.solve()
        else:
            so.conf_budget(limit)
            ok=so.solve_limited()
        if ok:
            p=extract({i for i in so.get_model() if i>0},coef,n,1,k)
            assert all(evaluate(p,n,x)==z for x,z in pats.items())
            return p


def build():
    s=samples()
    out={}
    for t in (16,15,14):
        y=s[f's{t}']^s[f's{t+1}']
        for k,r in [(3,2),(4,2),(4,3)]:
            for names in [['v6','v5','v4','v3',f'r{t}'],['v6','v5','v4',f'r{t}',f'a{t}']]:
                p=synth([s[n] for n in names],y,k,limit=250000,internal=r)
                if p: break
            if p: break
        assert p,t
        out[t]=dict(inputs=names,**p)
        print(t,out[t],flush=True)
    (ROOT/'analysis/decisions.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':build()
