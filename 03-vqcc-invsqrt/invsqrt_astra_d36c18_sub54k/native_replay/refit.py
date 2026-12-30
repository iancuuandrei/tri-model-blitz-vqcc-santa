# SPDX-License-Identifier: Apache-2.0
"""Reproduce the LP, guard search and endpoint choice natively on Windows.

The two DLLs are compiled from the C++ integer models before importing screen.
This script uses one native HiGHS worker. It never reads a circuit.
"""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[name]='1'
import json
from pathlib import Path
import numpy as np
from affine import from_config
from screen import Chart,BASE,TEMP,ideal,brief
from bounds import lattice
from model import phase_word

def raw_weights(cfg):
    co,h=from_config(cfg)
    t=np.arange(-2048,2048)
    z=[None]+[(t<0).astype(np.int64)]+[(~t>>(12-j))&1 for j in range(2,13)]
    raw=np.full(len(t),cfg[5],np.int64)
    for g,v in co.items():raw-=v*np.bitwise_xor.reduce([z[j] for j in g])
    assert np.array_equal(((raw>>1)&~1)|(t&1),h)
    return raw

def products(raw,mid,scores):
    # A parity product changes the half-unit intercept by -1 at the
    # selected indices. Only compare columns on which that change
    # affects the penalty near a binding absolute-margin constraint.
    def slack(a):
        t=np.arange(len(mid))
        h=((a>>1)&~1)|(t&1)
        return scores[t,np.clip(h-mid+7,0,14)]
    a,b=slack(raw),slack(raw-1)
    target=5_000_000
    ind=np.flatnonzero(((a<target)|(b<target))&(a!=b))
    u=np.bitwise_count(np.arange(4096,dtype=np.uint16)[:,None]&ind.astype(np.uint16))&1
    u=np.vstack((u,1-u))
    benefit=np.maximum(0,(target-a[ind])/1e6)**2-np.maximum(0,(target-b[ind])/1e6)**2
    benefit=np.maximum(-1e5,benefit)
    key=u@((a[ind]<0)&(b[ind]>=0)).astype(int)-.3*(u@(b[ind]<0).astype(int))
    keep=np.argsort(key)[-100:]
    r=u.astype(np.float32)@(u[keep].astype(np.float32)*benefit.astype(np.float32)).T
    # The same two Boolean forms can have multiple equivalent bases.
    # Preserve the selected spelling on exact ties for reproducibility.
    picked=(3584,2263)
    idx,jdx=np.where(r>=np.max(r)-.01)
    pairs=[(int(i),int(keep[j])) for i,j in zip(idx,jdx)]
    print('near-best pairs',len(pairs),'benefit',float(r.max()))
    return picked if picked in pairs else pairs[0]

def filler(c,h,mask):
    c.prepare(h)
    assert c.wrap==0
    n=262143
    k=c.k[:n].astype(np.int64)
    y=c.w[:n]>>k
    bits=0
    for j in range(1,10):
        off=k-j
        bit=(y&1)^((mask>>((off-1)%3))&1)
        bits+=((np.where(off>=4,1,bit)&(off>0))<<j)
    c.w[:n]=(y<<k)|bits
    if mask==6:
        assert np.array_equal(c.w[:n]&~1,phase_word(y,k)&~1)
    c.error[:n]=((c.w[:n].astype(np.uint64)<<28)-c.tar[:n]).view(np.int64)
    r,_=c.lp(1,mask=0,stop=False)
    return r

def fit():
    c=Chart((0,0))
    cfg=('511',1,15,6,0,6177)
    # Replicate the earlier ideal-body estimate with a floating offset.
    c.prepare(ideal(np.arange(-262144,262144))-1,mode=0,legacy=True)
    estimated,_=c.lp(1,stop=False)
    print('analytic ideal',brief(estimated))
    c.prepare(from_config(cfg)[1],legacy=True)
    first,ix=c.lp(1,mask=0,stop=False)
    print('untrimmed',brief(first))
    mid,s=lattice(c,first)
    chosen=products(raw_weights(cfg),mid,s)
    print('selected',chosen)
    assert chosen==(3584,2263)
    params=cfg+chosen
    h=from_config(params)[1]
    result=filler(c,h,6)
    assert not result['rejected'] and not result['free']
    print('attainable angles',brief(result))
    out=dict(result,config=params,rule='neon',mid=0,filler=6)
    (TEMP/'refit.json').write_text(json.dumps(out,indent=2))
    frozen=json.loads((BASE/'analysis/solution.json').read_text())
    if out['angles']!=frozen['angles']:
        raise ValueError('Angle vector drifted. See tmp/refit.json for the regenerated fit.')
    print('integer angles reproduced')
    return out
if __name__=='__main__':fit()
