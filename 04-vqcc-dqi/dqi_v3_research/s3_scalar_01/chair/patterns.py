# SPDX-License-Identifier: Apache-2.0
"""All 2584 no-stop compositions of 17 into gaps of one and two.
Also recover the exact positions of every real scalar gap on D,N.
"""
from fused_s17 import *
def fixtures():
    rng=np.random.default_rng(763220)
    def draw(n,lo=0):return rng.integers(lo,4096,size=n,dtype=np.uint16)
    prev=[(draw((1,3),1),zeros(0,3),[()])]
    for n in range(1,18):
        bins=[];profiles=[]
        for k in range(1,min(2,n)+1):
            u,v,t=prev[n-k]
            q=draw((k+1,u.shape[1]));q[k]=draw(u.shape[1],1)
            q[:-1,0::3]=0
            if k==2:q[1,1::3]=0
            b=prod(q,u);b[:len(v)]^=v
            c=zeros(n,u.shape[1]);c[:len(u)]=u
            bins.append((b,c));profiles+=[(k,)+p for p in t]
        prev.append((*[np.hstack(z) for z in zip(*bins)],profiles))
    B,C,prof=prev[-1];n=B.shape[1]
    assert len(prof)==len(set(prof))==2584 and n==7752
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
def paths():
    tab={};bad={};allp=Counter()
    for name,i,x in chunks(False):
        reasons,d,p,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[k for k,e in enumerate(reasons) if not e]
        if not ok:continue
        D=d[:,ok].astype(F.Z);N=p[:,ok].astype(F.Z)
        a,b,c,t,j=prepare(D,N)
        alive=np.ones(len(ok),bool)
        for k in range(17,0,-1):
            z=(c[-1]==0)&alive
            if z.any():
                if name not in tab:tab[name]={}
                loc=[i+ok[int(h)] for h in np.flatnonzero(z)]
                tab[name][k]=tab[name].get(k,[])+loc
            alive&=~z
            c[-1,~alive]=1
            if k>1:b,c=c,rem(b,c)[0]
        if name=='directed':
            # One genuine longer gap on a passing original port.
            for j in range(len(ok)):
                if alive[j]:continue
                q=Counter();solve(D[:,j:j+1],N[:,j:j+1],q)
                gap=max(e for n,e in q)
                if gap>2:
                    allp[gap]+=1
                    if gap not in bad:
                        bad[gap]=dict(row=i+ok[j],D=list(map(int,D[:,j])),N=list(map(int,N[:,j])),
                                      schedule=sorted([list(ij) for ij in q],reverse=True))
    assert sum(map(len,tab['weighted'].values()))==409
    assert max(bad)==13
    return dict(first_zero=tab,unsupported_directed_by_max_gap=dict(allp),examples=bad)
def main():
    x,y,k=fixtures()
    if '--fast' in sys.argv:
        x=x[::113];y=y[::113]
    v=run(x,y,joint)
    if '--fast' in sys.argv:return
    q=paths()
    v.update(patterns=k,**q)
    save('patterns',v,dict(scope='Three independent coefficient families per length-17 gap pattern, plus exact degree witnesses on the original input.'))
if __name__=='__main__':main()
