# SPDX-License-Identifier: Apache-2.0
"""Stiffness and confidence shape a continuously varying, reversible barrier."""
from lattice102 import *
def barrier(h,th,f):
    confidence=(1.03-2.*np.abs(th/STEP-np.rint(th/STEP)))**.68
    score=h*confidence
    count=int(np.clip(np.round(len(h.ravel())*f),1,h.size))
    cut=np.partition(score.ravel(),-count)[-count]
    x=score/(max(cut,1.e-16))
    # No historical max or lock mask. Every angle can change labels or leave a well.
    active=1/(1+(1./np.maximum(x,1e-8))**12)
    return 1.8*active+.018*(x/(1+x))**3,cut
def runfocus(log,raw,native,source,tree,ns,inner):
    eng,th,w,e=seed(raw,native,log,source,tree)
    sub=splitmass(e)
    mask=np.zeros_like(th,bool)
    prev=words(th)
    prevstrong=mask
    ledger=[]
    for i,f in enumerate(np.r_[0,np.geomspace(.00018,.12,int(.8*ns)),np.geomspace(.12,.98,ns-int(.8*ns)+1)[1:],1.]):
        h=chart_cost(th,w,e,sub)
        alpha,cut=barrier(h,th,f)
        if i==0:alpha.fill(0.)
        if f==1:alpha.fill(40.)
        eng.coef.copy_(gpu(h*alpha))
        th,w,it=eng.solve(th,w,inner if f<1 else inner*3,'adaptive',locked=mask,beta=1e-5,check=i==1)
        assert eng.free.all() and np.isfinite(th).all()
        dist=np.abs(th/STEP-np.rint(th/STEP))
        q=words(th)
        rec=dict(iteration=i,f=f,threshold=cut,steps=it,changed=int((prev!=q).sum()),prior_strong_changed=int((prevstrong&(prev!=q)).sum()),rms_tick=np.sqrt(np.mean(dist**2)),diag_remaining_mHa2=4.e6*np.sum(h*(STEP*dist)**2))
        prev,prevstrong=q,alpha>.25
        ledger.append(rec)
        if i%10==0 or f==1:
            rec.update(fit_mHa=eng.full(eng.x)[1])
            log('anneal',stage=True,**rec)
    err=snapshot(log,eng,th,w,e)
    return dict(method='adaptive',source=source,tree=tree,ns=ns,inner=inner,ledger=ledger,snap_mHa=err,evals=eng.calls,drift=eng.drift)
if __name__=='__main__':job(sys.argv[1],runfocus,*sys.argv[2:4],int(sys.argv[4]),int(sys.argv[5]))
