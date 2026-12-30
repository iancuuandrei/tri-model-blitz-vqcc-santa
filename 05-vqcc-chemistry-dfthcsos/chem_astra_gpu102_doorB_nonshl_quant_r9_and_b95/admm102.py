# SPDX-License-Identifier: Apache-2.0
"""Variable-metric ADMM with a true dual residual on the entire Givens chart."""
from lattice102 import *
def splitrun(log,raw,native,source,tree,ns,inner):
    eng,theta,w,e=seed(raw,native,log,source,tree)
    eng.prox=True
    split=splitmass(e)
    locked=np.zeros_like(theta,bool)
    dual=np.zeros_like(theta)
    previous_rho=np.zeros_like(theta)
    q=np.rint(theta/STEP)
    last=np.zeros_like(theta,bool)
    ledger=[]
    for i,f in enumerate(np.r_[np.geomspace(.00023,.15,int(.77*ns)),np.geomspace(.15,.998,ns-int(.77*ns)+1)[1:],np.ones(4)]):
        h=chart_cost(theta,w,e,split)
        dist=np.abs(theta/STEP-np.rint(theta/STEP))
        rank=h*(1.025-2*dist)**.66
        n=max(1,int(f*rank.size))
        threshold=np.partition(rank.ravel(),-n)[-n]
        # All entries strictly positive. Soft branches start weak and gain curvature later.
        rel=rank/max(1e-18,threshold)
        scale=.000002+1.4/(1+(1./np.maximum(1e-7,rel))**10)
        if f==1:scale.fill(3.*2.**(i-ns))
        rho=np.maximum(previous_rho,2*np.maximum(h,1e-12)*scale)
        previous_rho=rho
        # Unscaled multipliers survive changes of the diagonal penalty.
        z=dual/rho
        eng.coef.copy_(gpu(.5*rho))
        eng.center.copy_(gpu(q*STEP-z))
        theta,w,it=eng.solve(theta,w,inner,'admm',locked=locked,beta=1e-5,check=i==0)
        assert eng.free.all() and np.isfinite(theta).all()
        new=np.rint((theta+z)/STEP)
        primal=theta-new*STEP
        dual+=.55*rho*primal
        rec=dict(iteration=i,f=f,threshold=threshold,steps=it,changed=int((new!=q).sum()),prior_strong_changed=int((last&(new!=q)).sum()),dual_norm=np.linalg.norm(dual),rms_tick=np.sqrt(np.mean((primal/STEP)**2)),diag_remaining_mHa2=4.e6*np.sum(h*primal**2))
        q=new;last=scale>.1
        ledger.append(rec)
        if i%10==0 or f==1:
            rec.update(fit_mHa=eng.full(eng.x)[1]);log('admm',stage=True,**rec)
    err=snapshot(log,eng,q*STEP,w,e)
    return dict(method='D_ADMM',source=source,tree=tree,ns=ns,inner=inner,ledger=ledger,snap_mHa=err,evals=eng.calls,drift=eng.drift)
if __name__=='__main__':job(sys.argv[1],splitrun,*sys.argv[2:4],int(sys.argv[4]),int(sys.argv[5]))

