# SPDX-License-Identifier: Apache-2.0
"""Integer coverage of actual consecutive BM states and witness search on the domain."""
from pathlib import Path
import numpy as np
from numeric import frontend, main, reference, ROOT
from h1 import correction
from radix4 import fused, inverse
import json
from itertools import combinations
N=3133452

def scan():
    hit=np.zeros((13,1<<19),bool)
    co=json.loads((ROOT/'analysis/oriented135.json').read_text())
    worst=0.
    m0=1<<62
    for start in range(1,N+1,32768):
        x=np.arange(start,min(start+32768,N+1),dtype=np.int64)
        k,q,P=frontend(x)
        P ^= np.array(co["codes"])[np.maximum(0,k-7)]
        d=2*q+1
        U=2*P+correction()[(P>>7)+2048]
        y,_=main(q,U)
        w=y<<k
        v=w|(w>>26)
        phase=((w+((w>>26)&~127)).astype(np.uint64)<<28)+np.uint64(co["bias"])
        for j,jd in enumerate(co["delta"]):
            phase+=(((v>>j)&1)*jd).astype(np.uint64)
        truth,tol=reference(x)
        err=np.abs((phase-truth).view(np.int64))
        assert np.all(err<tol)
        slack=tol-err
        if int(slack.min())<m0:
            m0=int(slack.min())
            where=int(x[slack.argmin()])
        rat=err/tol
        if float(rat.max())>worst:
            worst=float(rat.max())
            xmax=int(x[rat.argmax()])
        V=(1<<27)+U
        for t in range(18,-1,-1):
            s=(V<0).astype(np.int64)
            if 1<=t<=13:
                a=(V>>(t-1))&2047
                key=((q-128)<<12)|(s<<11)|a
                hit[t-1,key]=True
            V=V+(2*s-1)*(d<<t)
    return hit,dict(inputs=N,min_margin=m0,margin_x=where,worst_ratio=worst,worst_x=xmax)

def find_cube(valid,n,y):
    # Repeatedly restrict a coordinate, preferring the child with fewer holes.
    # An entire cube with odd output parity is an exact ANF degree witness.
    state=np.arange(1<<n,dtype=np.int64)
    free=list(range(n))
    fixed={}
    while len(free)>=2:
        if np.all(valid[state]):
            p=int(np.bitwise_xor.reduce(y[state]))
            if p:
                return dict(degree=len(free),bound=len(free)-1,fixed=fixed,parity=p)
        a=[(int(np.count_nonzero(~valid[state[(state>>i)&1==v]])),i,v)
           for i in free for v in (0,1)]
        holes,i,v=min(a)
        fixed[i]=v
        state=state[(state>>i)&1==v]
        free.remove(i)
    return None

def run():
    hit,stats=scan()
    print(stats,flush=True)
    np.save(ROOT/"tmp/hit.npy",hit)
    rows=[]
    u=np.arange(1<<18,dtype=np.int64)
    s,d=(u>>10)&1,257+(u>>11)*2
    a=((u&1023)-(s<<10))&2047
    b=(((u>>9)&1)<<10)|(((u&511)-256)&1023)
    front=((u>>10)<<11)|a
    back=((u>>10)<<11)|inverse(b,s,d)
    fwd=fused(a,s,d)
    rev=inverse(b,s,d)
    for i,seen in enumerate(hit):
        sf=seen[front]
        sr=seen[back]
        rep=dict(t=i+1,total=int(seen.sum()),f_missing=int((~sf).sum()),b_missing=int((~sr).sum()),
                 forward=find_cube(sf,18,fwd),reverse=find_cube(sr,18,rev))
        print(rep,flush=True)
        rows.append(rep)
    stats['states']=rows
    (ROOT/"analysis/coverage.json").write_text(json.dumps(stats,indent=2)+"\n")

if __name__=="__main__":
    run()
