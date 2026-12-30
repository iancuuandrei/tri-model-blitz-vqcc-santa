# SPDX-License-Identifier: Apache-2.0
"""A 320-wave 7-bit grid diagnostic for the matched beta gate. No loader constraints."""
from device92 import *
from apex import STEP,dm,words,angles,splitmass,json
from guided94 import Guided,angular_costs,batches
def run(log,raw,native,source,scale):
    f=HERE/'runs'/source/'corrected.npz'
    assert f.resolve().is_relative_to(HERE/'runs')
    m=json.loads((f.parent/'cpu.json').read_text())
    assert digest(f)==m['corrected_sha256']
    z=dict(np.load(f))
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    apex.B=w.shape[1];beta=m['beta']
    th=angles(u,e)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-u))<1e-11
    eng=Guided(raw,tie,e,w.shape[-1],native,log)
    eng.next_dual=10**9;eng.replay_radius2=.0009
    eng.setmode(True);eng.free.fill_(True)
    sub=splitmass(e);mask=np.zeros_like(th,dtype=bool);previous=0
    for j,count in enumerate(batches(mask.size,1),1):
        h=angular_costs(th,w,e,sub)
        near=np.rint(th/STEP)
        delta=np.minimum(.5,abs(th/STEP-near))
        priority=h*(1.03-2.*delta)**.64
        priority[mask]=-1.
        needed=int(count)-previous
        ix=np.argpartition(-priority.ravel(),needed-1)[:needed]
        threshold=priority.ravel()[ix].min()
        th.ravel()[ix]=near.ravel()[ix]*STEP
        mask.ravel()[ix]=True
        previous=int(count)
        eng.set_guide(h,mask,threshold)
        budget=165 if j<=12 else 125 if j<=246 else 80
        n=650 if j==320 else max(1,round(budget*scale))
        th,w,it=eng.solve(th,w,n,'unconstrained',locked=mask,beta=beta,check=j==1)
        if j==1 or j%40==0:
            log('wave',stage=True,wave=j,steps=eng.accepted,locked=previous,target_mHa=eng.full(eng.x)[1])
    q=words(th)
    assert mask.all() and np.max(np.abs(th/STEP-np.rint(th/STEP)))<1e-9
    np.savez(log.path/'grid.npz',q=q,e=e,w=w)
    return dict(source=digest(f),start=source,shape=list(w.shape),beta=beta,scale=scale,accepted=eng.accepted,evals=eng.calls,waves=320,grid_sha256=digest(log.path/'grid.npz'))
if __name__=='__main__':job(sys.argv[1],run,sys.argv[2],float(sys.argv[3]))
