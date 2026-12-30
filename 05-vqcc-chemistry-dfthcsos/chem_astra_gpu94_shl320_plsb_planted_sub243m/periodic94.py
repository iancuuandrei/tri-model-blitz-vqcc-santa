# SPDX-License-Identifier: Apache-2.0
"""Astra 94. V7 chart solver, 320 stiffness waves with online feasible bit locks."""
from device92 import *
from apex import STEP,dm,words,angles,splitmass,json
from guided94 import Guided,angular_costs,batches
from locks94 import Lock,edgespec,order,chart,rank_profile
from orientation import sign_certificate
from periodic_wall94 import Bounded,reframe
from prefix94 import reuse
SOURCE=HERE.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined'
PIN='9ca77d979d41050450ddfac165c171f584a37fb060d24f16ae5afcc7e5dc9ad4'
def run(log,raw,native,name,nf,r,plant,seed,bscale):
    assert digest(SOURCE/'state.json')==PIN
    z=states.read(SOURCE);u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    assert w.shape==(11,127,37) and np.array_equal(tie.ravel(),np.arange(1397))
    perm=order(u,w,e,nf)
    assert np.array_equal(splitmass(e)[perm],splitmass(e[perm]))
    e=e[perm].copy()
    th,s=chart(angles(u,e),e,76)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-(1-2*s[:,None])*u))<1e-12
    widths=edgespec(nf,r)
    lock=Lock(widths,plant,seed)
    info=dict(run=name,source=PIN,nf=nf,r=r,plant=plant,seed=seed,scale=bscale,widths=widths,checks=lock.checks,
              pair_ranks=rank_profile(lock.checks),perm=perm.tolist(),formal_sign_safe=int(sign_certificate(e).sum()))
    savejson(log.path/'config.json',info)
    log('cold',stage=True,**info)
    eng=Bounded(raw,tie,e,w.shape[-1],native,log)
    eng.next_dual=10**9 # Chart mode has no dual hinge. Keep chemistry outside the GPU process.
    eng.replay_radius2=.0009
    eng.setmode(True)
    eng.free.fill_(True)
    sub=splitmass(e);mask=np.zeros_like(th,dtype=bool);previous=0
    common=reuse(e,info) if bscale==1.0 else None
    start=0
    if common:
        start,lock,th,w,mask,rec=common
        eng.accepted=rec['steps'];previous=int(mask.sum())
        info['common']=rec
        log('shared_waves',**rec)
    info['variant']='bounded';info['circular_wall']=True
    for j,count in enumerate(batches(mask.size,1),1):
        if j<=start:continue
        # Change only free representatives by exact integer turns at wave boundaries.
        center=lock.g[76:]*STEP
        th[~mask]-=(2*np.pi)*np.rint((th[~mask]-center[~mask])/(2*np.pi))
        h=angular_costs(th,w,e,sub)
        if j==start+1 or (j<=240 and j%10==0) or (240<j<=288 and j%4==0):
            th=reframe(th,e,mask,h,lock,log,j)
        near=np.rint(th/STEP)
        delta=np.minimum(.5,abs(th/STEP-near))
        priority=h*(1.03-2.*delta)**.64
        priority[mask]=-1.
        needed=int(count)-previous
        ix=np.argpartition(-priority.ravel(),needed-1)[:needed]
        threshold=priority.ravel()[ix].min()
        for ii in ix[np.argsort(-priority.ravel()[ix])]:
            i,k=divmod(int(ii),75)
            th[i,k]=lock.add(76+i,k,th[i,k]/STEP)*STEP
        mask.ravel()[ix]=True
        previous=int(count)
        eng.set_guide(h,mask,threshold)
        eng.steer(h,mask,j)
        budget=165 if j<=12 else 125 if j<=246 else 80
        if j==320:budget=650
        th,w,it=eng.solve(th,w,max(1,round(budget*bscale)),'SHL320',locked=mask,check=j==start+1)
        if j==1 or j%20==0:
            log('wave',stage=(j%80==0 or j==1),wave=j,steps=eng.accepted,locked=previous,forced=lock.nonnearest,clips=lock.clips,freedom=lock.hist)
        if j%80==0 or j in (280,300):
            np.savez(log.path/f'wave{j}.npz',theta=th,w=w,mask=mask,e=e)
    assert mask.all() and np.max(np.abs(th/STEP-np.rint(th/STEP)))<1e-9
    q=words(th);lock.check(q,76)
    np.savez(log.path/'grid.npz',q=q,e=e,w=w)
    return dict(**info,accepted=eng.accepted,evals=eng.calls,forced=lock.nonnearest,clips=lock.clips,freedom=lock.hist,waves=320,grid_sha256=digest(log.path/'grid.npz'))
if __name__=='__main__':
    name,nf,r,plant,seed,scale=sys.argv[1:]
    job(name,run,name,int(nf),r,int(plant),int(seed),float(scale))



