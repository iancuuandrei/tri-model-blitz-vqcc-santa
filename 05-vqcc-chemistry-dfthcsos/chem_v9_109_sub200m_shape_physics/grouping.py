# SPDX-License-Identifier: Apache-2.0
"""Balanced principal-orbital clustering and dictionary extraction."""
from block import *
def assign(scores,c):
    # Assign strongest preference first. Each group can host exactly c modes.
    r=scores.shape[1]
    cap=np.zeros(r,int)
    out=np.empty((r,c),int)
    for k in np.argsort(-np.ptp(scores,axis=1),kind='stable'):
        best=np.argmax(np.where(cap<c,scores[k],-np.inf))
        out[best,cap[best]]=k
        cap[best]+=1
    assert np.array_equal(np.sort(out.ravel()),np.arange(c*r))
    return out
def cluster(v,lam,r,b,c):
    # Density D_k=V_k^2 in packed coordinates. Normalize even for Ritz residual probes.
    d=np.empty_like(v)
    for k in range(0,len(v),32):
        vk=full(v[k:k+32])
        d[k:k+32]=pack(vk@vk)
    order=np.arange(r*c).reshape(c,r).T
    # B>76 has no orbital bottleneck. Use a smaller core for clustering only.
    h=min(60,b)
    def frames(groups,h):
        avg=np.stack([lam[g]@d[g] for g in groups])
        val,vec=np.linalg.eigh(full(avg))
        vec=vec[:,:,-h:]
        return vec, float(val[:,:N-h].sum())
    def profile(groups):
        vec,cost=frames(groups,h)
        return d@pack(vec@t(vec)).T, cost
    _,control=profile(order)
    centers=unit(d[:r])
    gs=assign(unit(d)@centers.T,c)
    best,loss=order,control
    losses=[]
    for _ in range(5):
        sim,cur=profile(gs)
        losses.append(cur)
        if cur<loss:
            best,loss=gs,cur
        # Freeze subspaces, optimize capacity-preserving pair exchanges.
        labels=np.empty(r*c,int)
        labels[gs.ravel()]=np.repeat(np.arange(r),c)
        gain=(sim-sim[np.arange(r*c),labels,None])*lam[:,None]
        changes=0
        for a in range(r):
            for z in range(a):
                ka,kz=np.argmax(gain[gs[a],z]),np.argmax(gain[gs[z],a])
                i,j=gs[a,ka],gs[z,kz]
                if gain[i,z]+gain[j,a]>1e-14 and labels[i]==a and labels[j]==z:
                    if best is gs: best=gs.copy()
                    gs[a,ka],gs[z,kz]=j,i
                    labels[i]=labels[j]=-1
                    gain[[i,j]]=-np.inf
                    changes+=1
        if not changes: break
    _,cur=profile(gs)
    if cur<loss: best,loss=gs,cur
    q,tail=frames(best,min(b,N))
    # Actual two-sided truncation, not just the one-sided trace proxy.
    def two(groups,basis):
        if b>=N: return 0.
        score=0.
        for g,Q in zip(groups,basis):
            core=Q.T@full(v[g])@Q
            score+=lam[g]@(1-(core**2).sum((1,2)))
        return float(score)
    q0,base=frames(order,min(b,N))
    return best,q,dict(core_dim=h,round_robin=control,core_loss=loss,one_sided=tail,baseline_one_sided=base,
                       two_sided=two(best,q),baseline_two_sided=two(order,q0),loss_trace=losses,
                       groups=best.tolist())
def dictionary(y,Q,b):
    # Leading orbital support + weighted simultaneous diagonalization by a covariance pencil.
    small=Q.T@full(y)@Q
    _,axes=np.linalg.eigh((small@small).sum(0))
    u=axes.T@Q.T
    if b>N:
        l,a=np.linalg.eigh(small[0])
        candidates=a.T@Q.T
        score=np.abs(l)*(1-np.max((candidates@u.T)**2,axis=1))
        u=np.vstack((u,candidates[np.argsort(-score)[:b-N]]))
    # Two alternating least-squares steps for the shared rank-one frame.
    for _ in range(3):
        p=atoms(u)
        w=np.linalg.solve((u@u.T)**2+1e-8*np.eye(b),p@y.T)
        normal=(w@w.T)*(u@u.T)
        rhs=np.einsum('bij,bj->bi',full(w@y),u)
        damp=1e-4*normal.trace()/b
        z=np.linalg.solve(normal+damp*np.eye(b),rhs+damp*u)
        u=unit(.5*u+.5*z)
    w=np.linalg.solve((u@u.T)**2+1e-10*np.eye(b),atoms(u)@y.T)
    return u,w
def frame(v,lam,r,b,c):
    groups,q,record=cluster(v,lam,r,b,c)
    u,w=map(np.stack,zip(*(dictionary(v[g]*np.sqrt(lam[g,None]),Q,b) for g,Q in zip(groups,q))))
    return u,w,record
def extra(u,w,r,b,c):
    # Eigenmodes with the largest uncovered positive energy supply residual groups.
    y=ymat(u,w)
    v=np.load('modes.npy',mmap_mode='r')
    projected=np.zeros(len(v))
    for k in range(0,len(v),80):
        projected[k:k+80]=np.square(y@v[k:k+80].T).sum(0)
    del y
    deficit=eig[:len(v)]-projected
    order=np.argsort(-deficit)[:r*c]
    a,z,rec=frame(v[order],deficit[order].clip(1e-10),r,b,c)
    rec.update(indices=order.tolist(),deficits=deficit[order].tolist())
    return a,z,rec
