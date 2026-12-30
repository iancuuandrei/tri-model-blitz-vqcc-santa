# SPDX-License-Identifier: Apache-2.0
"""A gauge-aware continuation. Free angles can cross the chart seam, and any
equivalent physical representation of a complete bank can be used if the
locked bits still have a joint completion. Large changes are steered away.
"""
from guided94 import Guided,gpu,np,t,dm
from locks94 import chart,STEP,Lock
from orientation import planted_shift
class Bounded(Guided):
    def __init__(self,*args):
        super().__init__(*args)
        self.center=gpu((planted_shift(1473)[76:].astype(float)-.5)*STEP)
        self.half=gpu(31.5*STEP)
        self.wall=t.zeros_like(self.guide)
    def distance(self,a):
        # A gauge repeats every 128 words. Penalize the circular distance only.
        d=a-self.center
        d=d-(2*np.pi)*t.round(d/(2*np.pi))
        return d-t.clamp(d,-self.half,self.half)
    def full(self,x):
        f,e=super().full(x)
        if self.mode:
            a,_=self.split(x)
            f+=float((self.wall*self.distance(a).square()).sum())
        return f,e
    def fg(self):
        info,g,d=super().fg()
        if self.mode:
            a,_=self.split(self.trial);ga,_=self.split(g)
            z=self.distance(a)
            info[0].add_((self.wall*z.square()).sum())
            ga.add_(2*self.wall*z*self.free)
        return info,g,d
    def steer(self,h,mask,j):
        # Frozen before each solve so that objective and adjoint agree.
        rate=.001 if j<230 else min(1.,.006*1.11**(j-230))
        self.wall.copy_(gpu(rate*(h+1e-14)*(~mask)))
def reframe(th,e,mask,h,old,log,j):
    new=Lock(old.widths,old.plant,old.seed)
    z,s=chart(th,e,76)
    # Every ideal reframe is an exact sign-only transformation.
    assert np.max(abs(dm.reconstruct_u_vectors(z/np.pi,e)-(1-2*s[:,None])*dm.reconstruct_u_vectors(th/np.pi,e)))<1e-11
    # Renew the data structure by bank and keep only exact changes. No
    # already locked word changes the orbital up to the single global sign.
    changed=kept=refused=0
    for b in range(4,93):
        lo=max(0,16*b-76);hi=min(len(th),16*b+16-76);sl=slice(lo,hi)
        if np.max(abs(th[sl]-z[sl]))<1e-8:continue
        fail=False
        for i,k in zip(*np.where(mask[sl])):
            i=lo+int(i);k=int(k)
            try:new.add(76+i,k,z[i,k]/STEP,True)
            except ValueError:fail=True;break
        if not fail:
            kept+=1;changed+=int(np.sum(abs(th[sl]-z[sl])>1e-8))
            th[sl]=z[sl]
            old.bank[b]=new.bank[b]
        else:refused+=1
    log('reframe',wave_index=j,changed=changed,kept=kept,refused=refused)
    return th


