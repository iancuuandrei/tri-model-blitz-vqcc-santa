# SPDX-License-Identifier: Apache-2.0
"""Fold an M16 mixed-rank follower into an M8 streaming circuit without changing any words."""
from synth import *
from leaders import compile_leader_38
from measure import strict
from trace80 import record

def fold(prev,cur):
    delta=payload(prev)^payload(cur);lo,hi,X,idx,fan=split(delta,16,5)
    assert len(delta)==1473 and len(idx)%2==0
    # In the M8 unfolding all dependent output residuals are a low table times the half bit.
    D=delta[:1472].reshape(184,8)
    Z=(D^D[:,:1]^D[:1]^D[0,0])[:,1:]
    out=[];extra=Z.copy()
    for i in range(0,len(idx),2):
        def vec(j):
            sel=(Z>>idx[j])&1
            extra[:]^=sel*np.uint64(fan[j])
            return [packed(v) for v in sel.T]
        x=vec(i);y=vec(i+1)
        out.append((fan[i]^fan[i+1],1,2,x[0],y[1]))
        x[1]^=y[1];y[0]^=x[0]
        for arr,L,s in [(x,[1,2,3,4,5,6],fan[i]),(y,[0,2,3,4,5,6],fan[i+1])]:
            for a,b in zip(L[::2],L[1::2]):out.append((s,1<<a,1<<b,arr[a],arr[b]))
    assert np.array_equal(extra,extra[np.arange(184)%2])
    h0=packed(np.arange(184)&1)
    sub={};lst=[];fans=[]
    for j in range(30):
        z=packed((extra[1]>>j)&1)
        c=solve(sub,z)
        if c is None:
            c=1<<len(lst);add(sub,z,c);lst.append(z);fans.append(0)
        for bi in bits(c):fans[bi]|=1<<j
    out.extend((s,y,0,h0,0) for s,y in zip(fans,lst))
    return out,len(lst)
def run():
    z,m,q,e,w,o,y=strict()
    rows=[]
    for k in range(4,15):
        prev=y[:,k*5-5:k*5];post=y[:,k*5:k*5+5]
        pairs,d=fold(prev,post)
        print(k,'pairs',len(pairs),d,flush=True)
        for seed in [77,6174,80,81]:
            try:
                ops,s=compile_leader_38(y,k,m['gauge'],pairs_cached=(pairs,0),seed=seed,n_threads=1)
                break
            except (AssertionError,ValueError) as err:print(k,seed,repr(err),flush=True)
        else:raise ValueError(k)
        r=record('strict_fold_'+str(k),ops,prev,post,dict(s,seed=seed,A=len(y),J=5,m=m['post_sign_m8'][k],L=7,half_rank=d))
        print(r,flush=True);rows.append(r);save('results/strict_fold.json',rows)
    check()
if __name__=='__main__':run()
