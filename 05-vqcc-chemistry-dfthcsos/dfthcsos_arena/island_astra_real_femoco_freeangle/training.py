# SPDX-License-Identifier: Apache-2.0
"""Nonuniform rank projection, hypercube matching and angular rate allocation."""
from model import *

def group_plan(u,w):
    # The high face of the cube differs by 2048 = 34 * 60 + 8 addresses.
    # Place the most sensitive groups opposite the weakest ones. Singleton
    # positions on the low face can carry large coordinates unpaired.
    _,cp=leverages(u,w)
    order=np.argsort(np.linalg.norm(cp,axis=1))
    first=order[-1:-33:-1]
    last=order[:33]
    groups=np.r_[first, last]
    assert len(set(groups))==len(groups)==65
    rows=np.empty((65,60),dtype=int)
    for i,g in enumerate(groups):
        rows[i]=np.argsort(cp[g])
    # Solve progressively along the cube. Sorting the sensitivity is optimal
    # for the 1-D rearrangement bound, but vectorwise matching can do better.
    # Groups 32 to 34 overlap the unpaired and one-body positions.
    return groups,rows

def apply_plan(x,groups,rows):
    return x[groups[:,None],rows]

def pair_rows(u,w,z,edges,bits,sync):
    groups,rows=group_plan(u,w)
    _,cp=leverages(u,w)
    cp=cp[groups]
    zg=z.reshape(65,60,75)[groups]
    # The low face meets 8 addresses in one group, then 52 in another.
    # Match the entire 60x60 high group over the already assigned low face.
    # Local cost is the small-angle projector metric with a Hamming tie-break.
    low=zg[np.arange(len(groups))[:,None],rows].reshape(-1,75)
    i0=2048
    n=len(low)-i0
    prev=low[:n]
    leverage=cp[np.arange(len(cp))[:,None],rows].reshape(-1)
    y=leverage[:n]
    estimates=np.ones((65,60,75))
    amp=np.zeros((3900,76))
    amp[:,0]=1.
    v=zg.reshape(-1,75)*(2*np.pi/(1<<bits))
    for k,(i,j) in enumerate(edges):
        estimates.reshape(-1,75)[:,k]=amp[:,i]**2
        amp[:,j]=amp[:,i]*np.sin(v[:,k])
        amp[:,i]*=np.cos(v[:,k])
    lowamp=estimates[np.arange(len(groups))[:,None],rows].reshape(-1,75)
    lowamp=lowamp[:n]
    lo=np.broadcast_to(np.array(sync),(75,))
    mask=(1<<lo)-1
    for g in range(i0//60,65):
        start=max(0,i0-g*60)
        ix=slice(g*60+start-i0,(g+1)*60-i0)
        high=rows[g,start:]
        z0=prev[ix,None]
        z1=zg[g,high][None]
        # Smallest correction with equivalent low bits, either side can move.
        diff=(z0-z1)&mask
        delta=np.minimum(diff,1+mask-diff)
        ma=lowamp[ix,None]*y[ix,None,None]**2
        mb=estimates[g,high][None]*cp[g,high][None,:,None]**2
        fac=ma*mb/(ma+mb+1e-40)
        loss=np.sum(delta**2*(fac+.3*np.minimum(ma,mb)),axis=2)
        hdist=np.bitwise_count(z0^z1).sum(axis=2)
        loss+=.001*hdist/450*(np.median(loss)+1e-9)
        _,ind=linear_sum_assignment(loss)
        rows[g,start:]=high[ind]
    return groups,rows

def sync_pairs(z,cp,edges,bits,sync):
    # Joint weighted least-squares on each angle's grid. The high address
    # corresponds to a lower weight in expectation, not by requirement.
    low=z[:len(z)-2048]
    high=z[2048:]
    delta=1<<np.array(sync)
    a=1<<(bits-1)
    d=((low-high+delta//2)%delta)-delta//2
    k=len(low)
    amp=np.zeros((len(z),76))
    amp[:,0]=1.
    allcost=np.empty(z.shape)
    for t,(i,j) in enumerate(edges):
        v=z[:,t]*(2*np.pi/(1<<bits))
        allcost[:,t]=(amp[:,i]*cp)**2
        amp[:,j]=amp[:,i]*np.sin(v)
        amp[:,i]*=np.cos(v)
    l,r=allcost[:k],allcost[-k:]
    change=np.rint(d*r/(l+r+1e-45)).astype(int)
    out=z.copy()
    out[:k]=(low-change)%(2*a)
    out[-k:]=(high+d-change)%(2*a)
    assert np.all((out[:k]^out[-k:])&(delta-1)==0)
    return out

def compress(u,w,o,c,cutoff=0):
    # Orthogonal truncation in the metric of the actual projectors. Restore
    # the sparse orientation using a Procrustes fit to the original columns.
    eig,wn,on,rot=projected(u,w,o)
    keep=(eig[:,:c]>=cutoff)
    wc=wn[:,:,:c]*keep[:,None]
    oc=on[:,:c]*keep
    scores=np.linalg.norm(w,axis=1)+.15*abs(o+w.sum(1))
    idx=np.argsort(-scores)[:,:c]
    ref=np.take_along_axis(w,idx[:,None],axis=2)
    ro=np.take_along_axis(o,idx,axis=1)
    mat=wc.transpose(0,2,1)@ref+.012*oc[:,:,None]*ro[:,None]
    l,_,rt=np.linalg.svd(mat)
    p=l@rt
    return wc@p,(oc[:,None]@p)[:,0],keep.sum(axis=1)

def norm2(w,o):
    return .25*np.sum((abs(w).sum(1)+abs(o+w.sum(1)))**2)

def rotate(w,o,nsteps=140):
    # Riemannian gradient on O(C)^R, with a Cayley retraction. The actual
    # unsmoothed objective is used for groupwise line search and acceptance.
    x=np.concatenate((w,(o+w.sum(1))[:,None]),axis=1)
    c=w.shape[2]
    q=np.eye(c)
    prev=np.sum(abs(x).sum(1)**2,axis=1)
    step=np.full((len(x),1,1),.01)
    for j in range(nsteps):
        eps=.003*.015**(j/max(1,nsteps-1))
        grad=x/np.hypot(x,eps)*abs(x).sum(1,keepdims=True)
        s=x.transpose(0,2,1)@grad
        s=s-s.transpose(0,2,1)
        a=step*s
        y=x@np.linalg.solve(q+a,q-a)
        val=np.sum(abs(y).sum(1)**2,axis=1)
        ok=val<prev
        prev[ok]=val[ok]
        x[ok]=y[ok]
        step*=np.where(ok,1.08,.48)[:,None,None]
    return x[:,:-1],x[:,-1]-x[:,:-1].sum(1)

def tune_offset(data,x,w,o,steps=80):
    # Penalize excursions below the official energy floor. All final
    # comparisons use exact (nonsmoothed) scalar quantities.
    trace=w.sum(1).ravel()
    l1=np.abs(w).sum(1).ravel()
    def f(t):
        h,ev,q=one(data,x,t)
        ds=np.hypot(ev,2.e-5)
        ze=np.hypot(t+trace,2.e-6)
        g=float(data['gap0']+ds.sum()-ev.sum()+.5*(t@t))
        lam=float(ds.sum()+.25*np.sum((l1+ze)**2))
        dg=-(x@pack((q.T*(ev/ds))@q))
        gl=dg+.5*(l1+ze)*(t+trace)/ze
        dg+=t+trace
        margin=min(g-3.9155,0)
        return (g*(2*lam-g)+1e6*margin**2, 2*((lam-g+1e6*margin)*dg+g*gl))
    res=minimize(f,o.ravel(),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-12,maxcor=10))
    best=1.e10
    out=o
    for t in (0.,.5,.9,.98,.995,1.):
        trial=o+(res.x.reshape(o.shape)-o)*t
        m=summary(data,x,w,trial)
        if m["E_gap"]>3.91495 and m["lambda_eff"]<best:
            best=m["lambda_eff"]
            out=trial.copy()
    return out

def probe():
    data=get_data()
    u,w,o,e=(data[n] for n in ('u','w','o','edges'))
    for b in [12]:
        z=encode(u,e,b)
        groups,rows=pair_rows(u,w,z,e,b,2)
        order=(groups[:,None]*60+rows).ravel()
        u,w,o,z=apply_plan(u,groups,rows),apply_plan(w,groups,rows),o[groups],z[order]
        _,cp=leverages(u,w)
        for sync in (0,1,2,3):
            zs=sync_pairs(z,cp.ravel(),e,b,sync)
            uq=unit(decode(zs,e,b).reshape(u.shape))
            x=factors(uq,w)
            print("sync",sync,np.linalg.norm(residual(data,x)),summary(data,x,w,o),np.sum(~decode(zs,e,b,True)[1]))
            if sync==2:
                for c in [36,32,28]:
                    wc,oc,ranks=compress(u,w,o,c,1.e-5)
                    xc=factors(uq,wc)
                    print("compress",c,int(np.sum(ranks)),np.linalg.norm(residual(data,xc)),summary(data,xc,wc,oc))
                    if c==32:
                        wc,oc=rotate(wc,oc)
                        xc=factors(uq,wc)
                        print("rotate",summary(data,xc,wc,oc))
                        oc=tune_offset(data,xc,wc,oc)
                        print("tune",summary(data,xc,wc,oc))
if __name__=="__main__":
    probe()
