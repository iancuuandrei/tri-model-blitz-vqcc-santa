# Astra 95. Identical S1 common prefix, remove only complete early links after wave 240.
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
def run(log,raw,native,name,spec,bscale,source,rate,depth):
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
    perm=config['perm'];widths=[0]*(15-depth)+[8]*depth;plant=False
    assert 0<=depth<=12 and spec=='S1_r8_12_fb2'
    parent=HERE/'runs'/spec
    m=json.loads((parent/'report.json').read_text())
    assert m['source']==pin and m['perm']==perm and m['scale']==1 and not m['plant']
    w240=parent/'wave240.npz'
    early=next(json.loads(line) for line in (parent/'events.jsonl').read_text().splitlines() if json.loads(line).get('wave')==240)
    assert early['forced']==0
    assert np.array_equal(splitmass(e)[perm],splitmass(e[perm]))
    e=e[perm].copy()
    th,s=chart(angles(u,e),e,76)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-(1-2*s[:,None])*u))<1e-12
    checks=chosen(8)
    lock=Lock(widths,plant,2041,checks)
    info=dict(run=name,source=pin,shared=spec,shared_waves=240,shared_steps=early["steps"],shared_hash=digest(w240),start=source,nf=sum(v>0 for v in widths),spec=spec,plant=plant,seed=2041,code_index=289,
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
    a=np.load(w240)
    mask=a['mask'];th=a['theta'];w=a['w'];previous=int(mask.sum())
    assert previous==early['locked']==11182 and np.array_equal(e,a['e'])
    for i,k in zip(*np.where(mask)):
        v=th[i,k]/STEP
        assert lock.add(76+int(i),int(k),v,True)==round(v)
    eng.accepted=early['steps'];lock.clips=early['clips']
    log('continuation',steps=eng.accepted,shared_waves=240,shared_hash=digest(w240),locked=previous,forced=lock.nonnearest)
    for j,count in enumerate(batches(mask.size,1),1):
        if j<=240:continue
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
        th,w,it=eng.solve(th,w,max(1,round(budget*bscale)),'SHL320',locked=mask,check=j in (241,260))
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
    name,depth=sys.argv[1:]
    job(name,run,name,'S1_r8_12_fb2',1.,'base',1.,int(depth))
