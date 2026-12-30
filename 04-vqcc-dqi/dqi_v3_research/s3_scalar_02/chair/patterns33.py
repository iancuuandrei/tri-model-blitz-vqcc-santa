# SPDX-License-Identifier: Apache-2.0
"""R32 fixture generator extended to every composition with jumps up to 3."""
from triple33 import *
def fixtures():
    rng=np.random.default_rng(763220)
    def draw(n,lo=0):return rng.integers(lo,4096,size=n,dtype=np.uint16)
    prev=[(draw((1,3),1),zeros(0,3),[()])]
    for n in range(1,18):
        bins=[];profiles=[]
        for k in range(1,min(3,n)+1):
            u,v,t=prev[n-k]
            q=draw((k+1,u.shape[1]));q[k]=draw(u.shape[1],1)
            q[:-1,0::3]=0
            if k==2:q[1,1::3]=0
            b=prod(q,u);b[:len(v)]^=v
            c=zeros(n,u.shape[1]);c[:len(u)]=u
            bins.append((b,c));profiles+=[(k,)+p for p in t]
        prev.append((*[np.hstack(z) for z in zip(*bins)],profiles))
    B,C,prof=prev[-1];n=B.shape[1]
    assert len(prof)==len(set(prof))==19513 and n==58539
    gamma=draw(n);gamma[1::3]=0
    A=mul(gamma,B);A[:17]^=C
    D=zeros(36,n);D[::2]=sq[A];D[1::2]=sq[B]
    # Choose the polynomial after conversion, then force its uniquely
    # determined input. No solver quotient or pivot outside the circuit.
    K=draw((35,n));K[:,0::3]=0;K[0,0::3]=1
    dp=zeros(35,n);dp[::2]=D[1::2]
    N=rem(prod(dp,K),D)[0]
    stats=Counter();w,_,_=solve(D,N,stats);eq(K,w)
    return np.vstack([D,N]).T,np.vstack([D,K]).T,len(prof)

def raw(s,w,rev):return program(s,w,rev,shifted=False)
if __name__=='__main__':
    quick='--fast' in sys.argv
    x,y,k=fixtures()
    if quick:x=x[::301];y=y[::301]
    v=run(x,y,raw)
    v['patterns']=k
    if quick:run(*inputs(True),program)
    write_result('patterns',v,scope='All compositions of 17 into 1,2,3 with three choices of coefficients, raw scalar core only.')
