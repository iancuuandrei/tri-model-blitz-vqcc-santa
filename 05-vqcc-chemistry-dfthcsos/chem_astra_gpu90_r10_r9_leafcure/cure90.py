# SPDX-License-Identifier: Apache-2.0
"""Astra-quant full grid sensitivity pricing, guided angular fit and physical acceptance."""
from apex import np, t, HERE, json, digest, angles, gpu, STEP, splitmass, clock, tensor, summary, dm
from quantize import Guided,locked_candidate,pair_polish,gap_retract,rotate
from relock import batches,angular_costs,measure
from cuda_prices90 import price
from tables import Checks
import states

def fit(eng,u,w,alpha_path=(.001,.001,.003,.003,.01,.01,.03,.03)):
    th=angles(u,eng.edges)
    mask=np.zeros_like(th,dtype=bool)
    eng.setmode(True)
    eng.free.fill_(True)
    for it,alpha in enumerate(alpha_path,1):
        s=price(eng,th,w,~mask,validate=it==1)
        # Guided adds sum(guide*sin^2(64*theta))/64^2. The spherical
        # chart keeps every U unit length without extra radial parameters.
        eng.guide.copy_(gpu(.25*alpha*s))
        th,w,k=eng.solve(th,w,250,'council',locked=mask,check=it==1)
        assert k==250
        assert np.max(abs(np.linalg.norm(dm.reconstruct_u_vectors(th/np.pi,eng.edges),axis=1)-1))<1e-12
        eng.log('periodic',block=it,alpha=alpha,steps=k,raw_mHa=measure(eng.raw,eng.tie,th,w,eng.edges))
    eng.guide.zero_()
    return th,w

def shl(eng,th,w,budget,variant='full'):
    log=eng.log
    sub=splitmass(eng.edges)
    counts=batches(th.size,1)
    mask=np.zeros_like(th,dtype=bool)
    th=th.copy()
    eng.setmode(True)
    eng.replay_radius2=.0009
    base=eng.accepted
    prev=0
    age=9999
    for j,cnt in enumerate(counts,1):
        h=angular_costs(th,w,eng.edges,sub)
        inner=budget+40 if j<=12 else (budget if j<=246 else min(80,budget))
        if j==320:inner=650
        if variant=='full':
            if age+min(inner,250)>250 or age>=250:
                s=price(eng,th,w,~mask)
                correction=s/np.maximum(4*h,1.e-30)
                age=0
            else:
                s=4*h*correction
            cur=.25*s
        else:
            cur=h
        near=np.rint(th/STEP)
        pri=cur*(1.03-2.*np.minimum(.5,abs(th/STEP-near)))**.64
        pri[mask]=-1.
        needed=int(cnt)-prev
        ix=np.argpartition(-pri.ravel(),needed-1)[:needed]
        threshold=float(pri.ravel()[ix].min())
        mask.ravel()[ix]=True
        prev=int(cnt)
        th[mask]=near[mask]*STEP
        eng.set_guide(cur,mask,threshold)
        th,w,k=eng.solve(th,w,inner,'SHL320',locked=mask,check=j==1)
        age+=k
        if j==1 or j%10==0:
            merit,e=eng.full(eng.x)
            log('wave',phase='SHL320',wave=j,steps=eng.accepted-base,locked=prev,free=th.size-prev,fit_mHa=e,merit=merit)
        if j in (80,120,160,240,320):
            sha=states.save(log.path/f'turn1_{j}',theta=th,w=w,locked=mask,edges=eng.edges)
            log('checkpoint',turn=1,wave=j,sha256=sha,raw_mHa=measure(eng.raw,eng.tie,th,w,eng.edges))
    assert mask.all() and abs(th/STEP-np.rint(th/STEP)).max()<1.e-9
    return locked_candidate(eng,th,w,'SHL320',rounds=320,accepted=eng.accepted-base,initial_locked=0,confidence=.64)

def run(raw,native,log,name,method,budget='125',variant='full'):
    from experiment import cold_state
    u,w,tie,ec=cold_state(log,raw,name)
    root=log.path.parent
    assert method in ('refined','protected') and variant in ('full','leaf','guide')
    folder=root/('align'+method)
    data=json.loads((folder/'report.json').read_text())
    assert data['parent_sha256']==json.loads((root/'continuous/report.json').read_text())['sha256']
    assert data['sha256']==digest(folder/'output/state.json')
    edges=states.read(folder/'output')['edges']
    np.save(log.path/'tree_edges.npy',edges)
    log('entry',stage=True,method=method,leaf_accepted=data['accepted'],variant=variant,sha256=data['sha256'],budget=int(budget))
    with Checks(log) as checks:
        eng=Guided(raw,tie,edges,w.shape[-1],native,log)
        eng.checks=checks
        eng.replay_radius2=.0009
        if variant=='leaf':
            from flat import Tangent
            f=Tangent(raw,tie,edges,w.shape[-1],native,log)
            u,w=f.fit(u,w,blocks=8,steps=250,eta=4.5e-5 if method=='refined' else 3e-5)
            del f
            th=angles(u,edges)
        else:
            th,w=fit(eng,u,w)
        rec=states.save(log.path/'prelock',theta=th,w=w,edges=edges)
        y=tensor(dm.reconstruct_u_vectors(th/np.pi,edges),w,tie)
        o,_=raw.offsets(y,w)
        wr,orr=gap_retract(raw,y,w,o)
        wr,orr=rotate(wr,orr)
        yr=tensor(dm.reconstruct_u_vectors(th/np.pi,edges),wr,tie)
        fixed,_=summary(raw,yr,wr,orr)
        log('prelock',stage=True,sha256=rec,raw_mHa=measure(raw,tie,th,w,edges),gap_corrected=fixed)
        start=shl(eng,th,w,int(budget),variant)
        tested=pair_polish(eng,start)
        scores=dict(SHL320=start[2]['e2_mHa'],pairs=tested[2]['e2_mHa'])
        best=min(scores,key=scores.get)
        folder=log.path/'candidates'/best
        z=json.loads((folder/'dfthc_math.json').read_text())
        assert digest(folder/'candidate.npz')==z['archive_sha256'] and z['mixed_at_M16']==[0]*5
        return dict(status='locked',tree=method,variant=variant,best=best,passes=scores,accepted=eng.accepted,evals=eng.calls,
                    parent_sha256=data['sha256'],candidate_sha256=z['archive_sha256'],max_anchor_drift_mHa=eng.drift,
                    fp64_trials=eng.direct_trials,e2_mHa=scores[best],provisional_one_body=True)

