# SPDX-License-Identifier: Apache-2.0
"""Astra 95. Differentiable parity and exact conditional locks from wave one."""
from device92 import *
from apex import STEP,dm,words,angles,splitmass,json
from guided94 import angular_costs,batches
from locks94 import Lock,chart,rank_profile
from layout95 import PIN,SOURCE
from lattice95 import envelope,choose
from parity95 import Parity
from bound94 import reframe
from codes95 import chosen
from orientation import sign_certificate
def run(log,raw,native,name,spec,bscale,source,rate):
    assert digest(SOURCE/'state.json')==PIN
    z=states.read(SOURCE);pin=PIN
    if source!='base':
        f=HERE/'runs'/source/'corrected.npz'
        assert f.resolve().is_relative_to(HERE/'runs')
        meta=json.loads((f.parent/'cpu.json').read_text())
        assert digest(f)==meta['corrected_sha256']
        pin=digest(f);z=dict(np.load(f))
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    assert w.shape==(11,127,37) and np.array_equal(tie.ravel(),np.arange(1397))
    config=json.loads((HERE/'layouts95.json').read_text())[spec]
    perm=config['perm'];widths=config['widths'];plant=config['plant']
    assert np.array_equal(splitmass(e)[perm],splitmass(e[perm]))
    e=e[perm].copy()
    th,s=chart(angles(u,e),e,76)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-(1-2*s[:,None])*u))<1e-12
    checks=chosen(max(widths))
    lock=Lock(widths,plant,2041,checks)
    info=dict(run=name,source=pin,start=source,nf=sum(v>0 for v in widths),spec=spec,plant=plant,seed=2041,code_index=289,
            scale=bscale,widths=widths,checks=lock.checks,rate=rate,fb=2,pair_ranks=rank_profile(lock.checks),
            perm=perm,formal_sign_safe=int(sign_certificate(e).sum()),parity_start=1,variant='Cardinal Fejer, conditional lattice and feasible cell lookahead')
    savejson(log.path/'config.json',info)
    log('cold',stage=True,**info)
    eng=Parity(raw,tie,e,w.shape[-1],native,log)
    eng.next_dual=10**9
    eng.replay_radius2=.0009
    eng.setmode(True)
    eng.free.fill_(True)
    eng.prepare(widths,checks,plant,2)
    eng.validate(log)
    sub=splitmass(e);mask=np.zeros_like(th,dtype=bool);previous=0
    # Activate the parity surrogate even before the first irreversible lock.
    h=angular_costs(th,w,e,sub)
    eng.steer95(h,mask,np.sort(h.ravel())[-106],1,th,None,rate)
    th,w,_=eng.solve(th,w,96,'prelock',locked=mask,check=True)
    for j,count in enumerate(batches(mask.size,1),1):
        h=angular_costs(th,w,e,sub)
        if j==1 or (j<=220 and j%10==0) or (220<j<=294 and j%3==0):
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
            th[i,k]=choose(lock,76+i,k,th[i],h[i])*STEP
        mask.ravel()[ix]=True
        previous=int(count)
        dom=envelope(lock,th,mask,h,threshold) if j>=205 and j<320 else None
        eng.steer95(h,mask,threshold,j,th,dom,rate)
        budget=165 if j<=12 else 125 if j<=246 else 80
        if j==320:budget=650
        th,w,it=eng.solve(th,w,max(1,round(budget*bscale)),'SHL320',locked=mask,check=j in (1,260))
        if j==1 or j%20==0:
            log('wave',stage=(j%40==0 or j==1),wave=j,steps=eng.accepted,locked=previous,forced=lock.nonnearest,clips=lock.clips,
                freedom=lock.hist,target_mHa=eng.full(eng.x)[1],conditional=int(np.sum(dom[1]<3)) if dom is not None else 0)
        if j%80==0 or j in (280,300):
            np.savez(log.path/f'wave{j}.npz',theta=th,w=w,mask=mask,e=e)
    assert mask.all() and np.max(np.abs(th/STEP-np.rint(th/STEP)))<1e-9
    q=words(th);lock.check(q,76)
    np.savez(log.path/'grid.npz',q=q,e=e,w=w)
    return dict(**info,accepted=eng.accepted,evals=eng.calls,forced=lock.nonnearest,clips=lock.clips,freedom=lock.hist,waves=320,grid_sha256=digest(log.path/'grid.npz'))
if __name__=='__main__':
    name,spec,scale,source,rate=sys.argv[1:]
    job(name,run,name,spec,float(scale),source,float(rate))
