# SPDX-License-Identifier: Apache-2.0
"""All 1/2 degree words up to length 17. Generate from independent output coordinates."""
from split17 import *

def histories():
    rng=np.random.default_rng(591176)
    def sample(k,nonzero=0):
        return rng.integers(nonzero,4096,size=k,dtype=np.int32)
    # Three families per gap pattern. First valuation case, second zero middle,
    # third unconstrained. Do not prohibit zero constant terms.
    prev=[]
    for n in range(18):
        b=blank(n+1,3);b[n]=sample(3,1)
        sheets=[(b,blank(n,3),np.full(3,n,dtype=np.int32),np.zeros(3,np.int32))]
        for k in (1,2):
            if k>n:continue
            u,v,s,count=prev[n-k]
            size=len(s)
            h=sample((k+1,size));h[-1]=sample(size,1)
            h[:-1,0::3]=0
            if k==2:h[1,1::3]=0
            b=prod(h,u);b[:len(v)]^=v
            sheets.append((b,cut(u,n),s,count+(k==2)))
        prev.append(tuple(np.hstack(z) for z in zip(*sheets)))
    B,C,st,gaps=prev[-1]
    N=len(st)
    assert N==3*6764 and max(gaps)==8 and set(st)==set(range(18))
    gamma=sample(N);gamma[1::3]=0
    A=mul(B,gamma);A[:17]^=C
    x=blank(71,N);x[:36:2]=A;x[1:36:2]=B;x[-1]=sample(N)
    y=x.copy()
    for r in range(2):
        f=sample((17,N))
        f[np.arange(17)[:,None]<st]=0
        alpha=series(B[::-1],f,17)[::-1]
        rhs=rem(prod(C,alpha),B)
        x[36+r:70:2]=rhs
        y[36+(1-r):70:2]=f
        assert (degree(alpha)<17-st).all()
        assert (first(rhs)>=st).all() or ((first(rhs)>=st)|~rhs.any(axis=0)).all()
    return x.T.astype(np.uint16),y.T.astype(np.uint16),dict(patterns=N//3,columns=N,stops=sorted(set(map(int,st))),
              max_doubles=int(max(gaps)),doubles=int(sum(gaps)),q_zero_family=N//3)

def main():
    check7();x,y,h=histories()
    print('HISTORIES',h,flush=True)
    stats=gate_test(x,y,solve_gates)
    ref=read(ROOT10/'receipts'/'split17.json')['VERIFIED']['physical']
    for k in ('forward_T','return_T','peak_Q','forward_ledger','return_ledger'):assert stats[k]==ref[k]
    finish10('all_patterns',dict(physical=stats,histories=h,
             scope='All 6764 gap patterns with terminal monomial. Independent linear equations for each input. Samples within a pattern, not exhaustive field values.'),
             dict(build=False,new_score=None,net_saving=None))
if __name__=='__main__':main()
