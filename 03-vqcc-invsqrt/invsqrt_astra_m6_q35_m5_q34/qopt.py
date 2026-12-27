# SPDX-License-Identifier: Apache-2.0
"""Exact quadratic minimization over a sampled subspace of the coefficient kernel."""
from modelscale import *
import random,json
from prefix import compact,solve
from pathlib import Path
from itertools import combinations

def rows(xx,yy):
    x,y,one=compact(xx,yy)
    n=len(x)
    keys=[()]+[(i,) for i in range(n)]+list(combinations(range(n),2))
    basis={};kernel=[]
    for j,key in enumerate(keys):
        w=one
        for i in key:w&=x[i]
        m=1<<j
        while w:
            p=w.bit_length()-1
            if p not in basis:
                basis[p]=(w,m);break
            a,b=basis[p];w^=a;m^=b
        if not w:kernel.append(m)
    cur=0
    while y:
        a,b=basis[y.bit_length()-1];cur^=b;y^=a
    def form(m):
        return [s for i,s in enumerate(keys) if m>>i&1]
    def mat(m):
        r=[0]*n
        m&=~((1<<(n+1))-1)
        while m:
            i,j=keys[(m&-m).bit_length()-1]
            r[i]^=1<<j;r[j]^=1<<i;m&=m-1
        return r
    def price(rows):
        B=[0]*n;r=0
        for w in rows:
            while w:
                p=w.bit_length()-1
                if not B[p]:
                    r+=1;B[p]=w;break
                w^=B[p]
        return r
    rng=random.Random(137)
    ms=[mat(v) for v in kernel]
    v=cur;state=mat(cur)
    best=price(state);bestval=v
    for _ in range(4300):
        i=rng.randrange(len(ms))
        a=[x^z for x,z in zip(state,ms[i])]
        d=price(a)
        if d<best:best=d;bestval=v^kernel[i]
        if d<=price(state) or rng.random()<.008:
            state=a;v^=kernel[i]
    ok=form(bestval)
    assert len(factors(ok)[1])==best//2
    return [],ok

def run(name):
    import modelscale
    old=modelscale.synth
    modelscale.synth=rows
    r=rare_signals(config(name))
    modelscale.synth=old
    print(name,[cost(p) for p in (r[0],[r[1]],r[2])],flush=True)
    (Path('analysis')/('class'+name+'.json')).write_text(json.dumps(r))
if __name__=='__main__':
    import sys
    for job in sys.argv[1:]:run(job)
