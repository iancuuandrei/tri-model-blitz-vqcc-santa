# SPDX-License-Identifier: Apache-2.0
"""All 42,762 degree patterns. R10/all_patterns generalized to height three.
Each sequence is generated from its last remainder, not decoded from the program.
"""
from triple import *
from orientation import j
from dual_solver17 import gate_test
def histories(kind):
    rng=np.random.default_rng(591177+kind)
    def sample(k,nonzero=0):return rng.integers(nonzero,4096,size=k,dtype=np.int32)
    prev=[]
    sizes=[1]
    for n in range(18):
        b=zeros(n+1,1);b[n]=sample(1,1)
        sheets=[(b,zeros(n,1),np.full(1,n,dtype=np.int32),zeros(1),zeros(1))]
        for k in (1,2,3):
            if k>n:continue
            u,v,s,count,last=prev[n-k]
            size=len(s)
            h=sample((k+1,size));h[-1]=sample(size,1)
            if kind==0:h[:-1]=0
            elif kind==1:
                if k>1:h[1]=0
                if k>2:h[2,::2]=0
            b=j.prod(h,u);b[:len(v)]^=v
            sheets.append((b,j.cut(u,n),s,count+(k==3),np.full(size,k,dtype=np.int32)))
        prev.append(tuple(np.hstack(z) for z in zip(*sheets)))
        if n:sizes.append(1+sum(sizes[-3:]))
        assert len(prev[n][2])==sizes[-1]
    B,C,st,gaps,last=prev[-1]
    del prev,sheets
    N=len(st)
    assert N==42762 and max(gaps)==5 and set(st)==set(range(18))
    gamma=sample(N)
    if kind==1:gamma*=0
    A=mul(B,gamma);A[:17]^=C
    x=zeros(71,N);x[:36:2]=A;x[1:36:2]=B;x[-1]=sample(N)
    y=x.copy()
    for r in range(2):
        f=sample((17,N))
        f[np.arange(17)[:,None]<st]=0
        alpha=j.series(B[::-1],f,17)[::-1]
        rhs=j.rem(j.prod(C,alpha),B)
        x[36+r:70:2]=rhs
        y[36+(1-r):70:2]=f
        assert (j.degree(alpha)<17-st).all()
        assert ((j.first(rhs)>=st)|~rhs.any(axis=0)).all()
    return x.T.astype(np.uint16),y.T.astype(np.uint16),dict(family=kind,patterns=N,stops=sorted(set(map(int,st))),
              max_triples=int(max(gaps)),triples=int(sum(gaps)),with_triples=int(sum(gaps>0)),full_rank=int(sum(st==0)))
def run(impl=triple,tag='patterns'):
    q='--fast' in sys.argv
    out=[]
    for kind in ([2] if q else (0,1,2)):
        x,y,h=histories(kind)
        if q:
            ix=np.r_[np.arange(0,len(x),37),len(x)-1]
            x,y=x[ix],y[ix]
        print('VERIFIED generated',len(x),h,flush=True)
        a=gate_test(x,y,impl)
        print('VERIFIED',kind,a['sign_lane_pairs'],flush=True)
        out.append(dict(physical=a,histories=h))
    finish(tag,dict(families=out),scope='Every composition with parts up to three and sum at most 17 at three coefficient choices. Not exhaustive field values.')
if __name__=='__main__':run()
