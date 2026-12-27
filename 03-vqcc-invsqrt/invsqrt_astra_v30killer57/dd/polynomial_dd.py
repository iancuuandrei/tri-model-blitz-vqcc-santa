# SPDX-License-Identifier: Apache-2.0
"""Synthesize a signed parity polynomial from the DD midpoint expansion."""
import numpy as np
from itertools import combinations
from functools import lru_cache

def derive(m,L,g=0,cb=None,unit=1,degree=4):
    b=27-m-L
    if cb is None:cb=20-2*m
    t=np.arange(-(1<<(b-1)),1<<(b-1),dtype=np.int64)
    x=(t+.5)*(2.**(L-27))
    s=b-cb
    u=((t>>s)+.5)*(2.**(L+s-27))
    y=(1.5*x*x+2.5*u**3+(35./8)*u**4+(63./8)*u**5)*2.**(27+g)
    z=np.roll(y,len(t)//2)
    for i in range(b):
        a,bv=z.reshape(-1,2,1<<i).transpose(1,0,2)
        a[:],bv[:]=(a+bv)*.5,(a-bv)*.5
    k=np.rint(-2*z/unit).astype(np.int64)
    terms={int(i):int(k[i])*unit for i in np.flatnonzero(k) if i and int(i).bit_count()<=degree}
    h=sum(v*((np.bitwise_count((t&i).astype(np.uint32))&1).astype(np.int64)) for i,v in terms.items())
    bias=int(np.rint(np.mean(y-h)))
    return dict(s=[m,0],L=L,g=g,cb=cb,unit=unit,degree=degree,terms=terms,bias=bias,par=1)

def values(cfg):
    m=cfg['s'][0];L=cfg['L']
    n=26-m-L
    t=np.arange(-(1<<n),1<<n,dtype=np.int64)
    h=np.full(len(t),cfg['bias'],dtype=np.int64)
    for i,v in cfg['terms'].items():
        h+=v*((np.bitwise_count((t&int(i)).astype(np.uint32))&1).astype(np.int64))
    return ((h>>cfg['g'])&~1)+(t&1)

def plan(cfg,mid=None):
    from predict import domain,synth
    D=domain(cfg)
    p,u,b,L=D
    last=int((u-p).max()).bit_length()
    if mid is None:mid=(L+last)//2
    segs=[L,mid,last] if mid else [L,last]
    pred=[]
    for A,B in zip(segs,segs[1:]):
        z=[synth(cfg,D,A,B,i) for i in (0,1)]
        if not all(z):return
        pred.append(z)
    cfg.update(pred=pred)
    return cfg
