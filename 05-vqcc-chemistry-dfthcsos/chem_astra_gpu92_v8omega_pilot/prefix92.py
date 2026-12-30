# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors, restricted to the free prefix by #92.
from physics import *
def polish_one(h,q,edges,stop,rounds=6):
    """Monotonic one-body coordinate and within-row pair search."""
    gen=np.random.default_rng(411)
    q=q.copy()
    rows=decode(q,edges)
    err,ev,v,vals,order=matched(h,rows)
    cost=np.vdot(err,err)
    below=splitmass(edges)
    turn=np.repeat(np.array([-1,1,-2,2]),stop)
    col=np.arange(len(turn))%stop
    cs=np.cos(turn[:,None]*STEP)-1.
    sn=np.sin(turn[:,None]*STEP)
    for _ in range(rounds):
        old=cost
        for j in gen.permutation(N):
            # The derivative at a split is propagated to every descendant.
            r=np.zeros(N)
            r[0]=1.
            jac=np.zeros((75,N))
            cc=np.cos(q[j].astype(float)*STEP)
            ss=np.sin(q[j].astype(float)*STEP)
            for k,(a,b) in enumerate(edges):
                jac[:k,b]=ss[k]*jac[:k,a]
                jac[:k,a]*=cc[k]
                jac[k,a],jac[k,b]=-ss[k]*r[a],cc[k]*r[a]
                r[a],r[b]=cc[k]*r[a],ss[k]*r[a]
            d=cs*below[col]*r+sn*jac[col]
            one=vals[j]*(err-vals[j]*np.outer(r,r))
            prod=d@one
            delta=2*(2*(prod@r)+(prod*d).sum(1))
            two=delta[:,None]+delta+4*(prod@d.T)
            two[col[:,None]==col]=np.inf
            pair=np.unravel_index(two.argmin(),two.shape)
            moves=[pair,(int(delta.argmin()),)] if two[pair]<delta.min() else [(int(delta.argmin()),)]
            for move in moves:
                trial=q[j].astype(int)
                for idx in move:
                    trial[col[idx]]+=turn[idx]
                trial=(trial%128).astype("u1")
                updated=rows.copy()
                updated[j]=decode(trial[None],edges)[0]
                er,_,_,val,_=matched(h,updated)
                f=float(np.vdot(er,er))
                if f<cost-1.e-12:
                    rows,err,vals,cost=updated,er,val,f
                    q[j]=trial
                    break
        if old-cost<1.e-11:
            break
    return q,rows,math.sqrt(cost)


