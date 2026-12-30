# SPDX-License-Identifier: Apache-2.0
# Adapted from #94: align top 32, isolate the mixed bank and admit bank-local check sets.
from recover94 import *
from lattice95 import choose
def constrained_grid(h,edges,lock,share=.068,inner=36,priority_factor=1.0):
    """Lock one-body eigenvectors in a scaled FP64 angular chart."""
    ev,v=np.linalg.eigh(h)
    order=np.argsort(-abs(ev)); slots=np.r_[np.arange(32),np.arange(32,64).reshape(2,16).T.ravel(),np.arange(64,76)];r=np.empty(N,int);r[slots]=order;th=chart(angles(v.T[r],edges),edges,0)[0]
    unlocked=np.array([next((5*(i-1) for i,r in enumerate(lock.at(j).widths) if r),75) for j in range(N)])
    hard=np.arange(75)[None,:]>=unlocked[:,None]
    mask=np.zeros_like(th,dtype=bool)
    center=(lock.g[:N].astype(float)-.5)*STEP
    half=31.5*STEP
    gain=1.
    occ=np.zeros(N,dtype=int)
    lev=[]
    for a,b in edges:
        lev.append(int(occ[a]))
        occ[b]=occ[a]=occ[a]+1
    levels=[(k,edges[k,0],edges[k,1]) for k in
            (np.flatnonzero(np.asarray(lev)==d) for d in range(max(lev)+1))]
    def forward(x):
        c,s=np.cos(x),np.sin(x)
        u=np.zeros((N,N))
        u[:,0]=1.
        amp=np.empty_like(th)
        for k,a,b in levels:
            z=u[:,a]
            amp[:,k]=z
            u[:,a],u[:,b]=z*c[:,k],z*s[:,k]
        return u,amp,c,s
    def objective(z):
        x=th+scale*z.reshape(th.shape)
        u,amp,c,s=forward(x)
        i,j=linear_sum_assignment(-np.abs(u@v))
        vals=np.empty_like(ev)
        vals[i]=ev[j]
        err=(u.T*vals)@u-h
        grad=2.*vals[:,None]*(u@err)
        g=np.empty_like(th)
        for k,a,b in reversed(levels):
            l,r=grad[:,a],grad[:,b]
            g[:,k]=amp[:,k]*(c[:,k]*r-s[:,k]*l)
            grad[:,a]=c[:,k]*l+s[:,k]*r
        barrier=(x-center-np.clip(x-center,-half,half))*hard
        reg=barrier_strength*stiff0**2
        g+=reg*barrier
        return .5*(np.vdot(err,err)+np.sum(reg*barrier**2)),(g*scale).ravel()
    while not mask.all():
        u,amp,_,_=forward(th)
        _,_,_,vals,_=matched(h,u)
        stiff=np.abs(vals[:,None]*amp)
        count=min((~mask).sum(),max(14,int((~mask).sum()*share)))
        stiff0=stiff.copy()
        delta=abs(th/STEP-np.rint(th/STEP))
        stiff=stiff*np.where(hard,priority_factor,1.)*(1.025-2*delta)**.26
        stiff[mask]=-1.
        barrier_strength=min(.08,.003+.08*mask.mean()**2)
        ids=np.argpartition(-stiff.ravel(),count-1)[:count]
        mask.ravel()[ids]=True
        for idx in ids[np.argsort(-stiff.ravel()[ids])]:
            i,j=divmod(int(idx),75)
            th[i,j]=(choose(lock.at(i),i,j,th[i],(vals[i]*amp[i])**2) if hard[i,j] else round(th[i,j]/STEP))*STEP
        if not mask.all():
            scale=np.where(mask,0.,1./np.maximum(1.e-4,stiff0))
            result=minimize(objective,np.zeros(th.size),jac=True,method="L-BFGS-B",
                            options=dict(maxiter=inner,ftol=1.e-14,gtol=1.e-8,maxcor=13))
            th+=scale*result.x.reshape(th.shape)
    from v8_plsb_splitL_patch import replant
    q=words(th)
    a=replant(q,edges,lock.g[:N,:5]>>6)
    assert np.array_equal(a[hard],q[hard])
    return a

