# SPDX-License-Identifier: Apache-2.0
"""Annealed tanh forward, then exact rounded forward. Identity pullback throughout (STE)."""
from lattice102 import *
from refit102 import audit_refit
def runste(log,raw,native,source,tree,inner):
    eng,th,w,e=seed(raw,native,log,source,tree)
    eng.target.copy_(gpu(raw.M))
    eng.beta.zero_();eng.gamma.zero_()
    shadow=gpu(th)
    mom=t.zeros_like(shadow)
    var=t.zeros_like(shadow)
    def forward(tau):
        x=shadow/STEP
        if tau==0:return t.round(x)*STEP
        floor=t.floor(x)
        return (floor+.5+.5*t.tanh((x-floor-.5)*tau)/math.tanh(.5*tau))*STEP
    ledger=[]
    schedule=[.3,.65,1.1,1.7,2.4,3.3,4.7,7.,12.,24.]+[0]*8
    best=float('inf')
    prev=words(th)
    for i,tau in enumerate(schedule):
        eng.x.copy_(eng.join(forward(tau),gpu(w)))
        start=eng.anchor()
        a,b=eng.split(eng.trial)
        b.copy_(gpu(w))
        mn=float('inf')
        bestth=None
        for j in range(inner):
            a.copy_(forward(tau))
            info,g,d=eng.eval()
            # Gradient with respect to the effective chart is passed to the shadow unchanged.
            if info[1]<mn:
                mn=float(info[1]);bestth=a.clone()
            grad=eng.split(g)[0]
            mom.lerp_(grad,.15);var.lerp_(grad.square(),.035)
            phase=(i*inner+j)/(len(schedule)*inner-1)
            lr=.00008+.013*.5*(1+math.cos(math.pi*phase))
            shadow.addcdiv_(mom,var.sqrt().add_(1.e-12),value=-STEP*lr)
            if (j+1)%64==0:
                eng.x.copy_(eng.trial)
                err=eng.anchor()
                assert abs(err-info[1])<.001
        # Exact minimization of each W block, alternating with chart updates.
        theta=cpu(bestth)
        rows=dm.reconstruct_u_vectors(theta/np.pi,e)
        w,fit=audit_refit(rows,w,raw.M,3)
        assert abs(fit['before_mHa']-mn)<.001
        q=words(theta)
        rec=dict(iteration=i,tau=tau,hard=tau==0,steps=inner,start=start,lr_ticks=lr,changed=int((q!=prev).sum()),fit=fit)
        prev=q
        if not tau and fit['after_mHa']<best:
            best=fit['after_mHa']
            np.savez(log.path/'snap.npz',q=q,e=e,w=w)
            rec['winner']=True
        if not tau:
            # Pull misclassified words just inside the selected cell. No persistent mask.
            shadow.copy_(bestth+(shadow-bestth).clamp(-.48*STEP,.48*STEP))
        log('ste',stage=True,**rec);ledger.append(rec)
        gc.collect()
    return dict(method='B_STE',source=source,tree=tree,ledger=ledger,snap_mHa=best,sha256=digest(log.path/'snap.npz'))
if __name__=='__main__':job(sys.argv[1],runste,*sys.argv[2:4],int(sys.argv[4]))
