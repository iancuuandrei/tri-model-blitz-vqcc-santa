# SPDX-License-Identifier: Apache-2.0
"""Second, full FP64 #113 StageLM endgame. Same lock schedule as J1."""
import prefix132 as base
from prefix132 import *
class FP64Lock(Lock):
    def polish(self,count,cg):
        th,w=self.split(self.x)
        mask=(~self.active).view(self.r,self.b,75)
        model=stage_lm.StageLM(self.p.target,self.chart.ed,th.view(self.r,self.b,75),w,mask,damping=getattr(self,'damping',1.e-4))
        # One full, direct #113 step on each stage. The common driver also
        # runs another independent solve at measurement stages.
        step=model.step(cg=12)
        self.damping=max(1.e-9,min(step['damping'],.001))
        self.lm+=int(step['accepted'])
        self.x=self.join(model.theta,model.w)
        assert not bool(((self.split(self.x)[0]-th)[~self.active]!=0).any())
def init113(p,x,e,w,L):
    job=FP64Lock(p,e,decode(x[N:],e),w,beta=2.8e-7)
    job.x=job.join(gpu(x[N:]*STEP),gpu(w))
    job.active[:,gpu(locked(L),t.bool)]=False
    return job
if __name__=='__main__':
    base.init=init113
    assert sys.argv[1:]==['B1_k3']
    try:base.main()
    except Exception:
        import traceback
        traceback.print_exc()
        failed=True
    else:failed=False
    done(t,'end113_B1_k3')
    if failed:raise SystemExit(1)

