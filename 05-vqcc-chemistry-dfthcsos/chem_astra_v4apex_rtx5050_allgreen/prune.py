# SPDX-License-Identifier: Apache-2.0
"""Curvature-ranked bit clearing with complete exact checks after joint changes."""
from apex import (np,N,D,STEP,unpack,tensor,summary,decode,splitmass)
from quantize import gap_retract, matched, absorb_one

def chart_gradient(q,edges,gu):
    th=q.astype(float)*STEP
    c,s=np.cos(th),np.sin(th)
    u=np.zeros((len(q),N))
    u[:,0]=1.
    amp=np.empty_like(th)
    for k,(a,b) in enumerate(edges):
        amp[:,k]=u[:,a]
        u[:,a],u[:,b]=c[:,k]*amp[:,k],s[:,k]*amp[:,k]
    v=gu.copy()
    g=np.empty_like(th)
    for k in reversed(range(N-1)):
        a,b=edges[k]
        g[:,k]=amp[:,k]*(c[:,k]*v[:,b]-s[:,k]*v[:,a])
        v[:,a]=c[:,k]*v[:,a]+s[:,k]*v[:,b]
    return g,amp

def two_terms(eng,q,w):
    u=decode(q,eng.edges)
    y=tensor(u,w,eng.tie)
    res=y.T@y-eng.raw.M
    gr=(w@(y@res).reshape(len(w),-1,D)).reshape(-1,D)
    gu=2*(unpack(gr)@u[:,:,None])[:,:,0]
    grad,amp=chart_gradient(q,eng.edges,gu)
    a=(w@y.reshape(len(w),-1,D)).reshape(-1,D)
    mu=np.einsum("ij,ij->i",a,a)
    return grad,mu[:,None]*amp**2

def rank_changes(q,bit,grad,h):
    # Work in [-32,31], only coarsen entries whose lower bits are
    # already clear. Both adjacent multiples clear the selected bit.
    step=1<<bit
    x=(q.astype(int)+64)%128-64
    use=(x%(step*2))==step
    delta=step*STEP
    up=h*delta**2+grad*delta
    down=h*delta**2-grad*delta
    # Prefer the direction towards zero near a tie.
    up+=np.where(x>0,.025*delta**2*h,0.)
    down+=np.where(x<0,.025*delta**2*h,0.)
    up[x+step>31]=np.inf
    down[x-step<-32]=np.inf
    choice=np.where(up<down,x+step,x-step)
    score=np.minimum(up,down)
    score=np.maximum(score,.06*h*delta**2)
    ids=np.flatnonzero(use&np.isfinite(score))
    ids=ids[np.argsort(score.ravel()[ids],kind="stable")]
    return ids,(choice.ravel()[ids]%128).astype("u1")

def prefix(q,ids,values,trial,first):
    """Only keep an actually measured feasible prefix. No assumption of exact monotonicity."""
    lo,hi,best=0,len(ids),None
    n=min(first,hi)
    while hi>lo:
        cand=q.copy()
        cand.ravel()[ids[:n]]=values[:n]
        got=trial(cand)
        if got is None:
            hi=n-1
            n=(lo+hi+1)//2
        else:
            best=got
            lo=n
            n=min(hi,max(lo+1,2*lo)) if lo*2<=hi else (lo+hi+1)//2
    return lo,best

def prune(eng,rec):
    from endgame import archive,read_candidate
    raw,log,tie,edges=eng.raw,eng.log,eng.tie,eng.edges
    z=read_candidate(eng,rec)
    w=z["W"]
    offset=z["H2_I"]-w.sum(1)
    one=z["angle_words"][:N].copy()
    q=z["angle_words"][N:].copy()
    base=rec["official"]
    assert rec["pruning_gate"]
    rows=decode(one,edges)
    start=base["error_2"]*1000
    # Reserve part of the squared-error margin for successively coarser bins.
    cap=19.94965
    for bit,share in enumerate((.76,.94,.989,.998,1.)):
        budget=np.sqrt(start*start+share*max(0.,cap*cap-start*start))
        g,h=two_terms(eng,q,w)
        ids,values=rank_changes(q,bit,g,h)
        def trial(candidate):
            u=decode(candidate,edges)
            y=tensor(u,w,tie)
            ww,oo=gap_retract(raw,y,w,offset)
            yy=tensor(u,ww,tie)
            m,H=summary(raw,yy,ww,oo,rows)
            if m["e1_mHa"]>19.87:
                oa=absorb_one(raw,yy,ww,oo,rows,cut=.01970)
                ww,oo=gap_retract(raw,yy,ww,oa)
                yy=tensor(u,ww,tie)
                m,H=summary(raw,yy,ww,oo,rows)
            if (m["e1_mHa"]>19.895 or m["lambda_eff"]>rec["lambda_cap"]-.00001 or m["E_gap"]<=3.914898):
                return None
            m["e2_mHa"]=1000*np.linalg.norm(yy.T@yy-raw.M)
            if m["e2_mHa"]>budget:
                return None
            return candidate,ww,oo,m
        n,best=prefix(q,ids,values,trial,2200 if bit==0 else 300)
        if not n:
            log("two_prune",bit=bit,cleared=0,available=len(ids))
            continue
        q,w,offset,metrics=best
        log("two_prune",bit=bit,cleared=n,available=len(ids),budget=budget,metrics=metrics)
    y=tensor(decode(q,edges),w,tie)
    m,H=summary(raw,y,w,offset,rows)
    e1=m["e1_mHa"]
    for bit,share in enumerate((.73,.93,.989,.998,1.)):
        budget=np.sqrt(e1*e1+share*max(0.,19.895**2-e1*e1))
        err,_,_,vals,_=matched(H,rows)
        grad,amp=chart_gradient(one,edges,vals[:,None]*(rows@err))
        ids,values=rank_changes(one,bit,grad,.5*(vals[:,None]*amp)**2)
        def trial(candidate):
            updated=decode(candidate,edges)
            v=1000*np.linalg.norm(matched(H,updated)[0])
            return (candidate,updated,v) if v<=budget else None
        n,best=prefix(one,ids,values,trial,80)
        if not n:
            log("one_prune",bit=bit,cleared=0,available=len(ids))
            continue
        one,rows,v=best
        log("one_prune",bit=bit,cleared=n,available=len(ids),e1_mHa=v,budget=budget)
    rec2=archive(eng,"pruned",q,w,one,offset)
    final=read_candidate(eng,rec2)["angle_words"]
    initial=z["angle_words"]
    count=int((final!=initial).sum())
    log("bit_changes",changed_words=count,
        one_counts_before=[int(((initial>>j)&1).sum()) for j in range(7)],
        one_counts_after=[int(((final>>j)&1).sum()) for j in range(7)],
        multiples_before=[int((initial%(1<<j)==0).sum()) for j in range(1,6)],
        multiples_after=[int((final%(1<<j)==0).sum()) for j in range(1,6)])
    return rec2 if rec2["pruning_gate"] and count>0 else None
