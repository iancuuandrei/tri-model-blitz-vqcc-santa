# Astra 98. Two shapes, same physical schedule. Changes in locks98.py.
# SPDX-License-Identifier: Apache-2.0
"""Astra 96. Adapted from the #83 relock and focus schedules. No hard follower constraint here."""
from device92 import *
from apex import STEP,dm,words,angles,splitmass,json
from guided94 import Guided,angular_costs,batches
points=(332,1072,3462,11182,25008,104775)
def early_schedule():
    # Keep every requested checkpoint exact. Geometric spacing away from the single-word floor.
    counts=[]
    for end,n in zip(points,(240,248,248,248,60,100)):
        start=counts[-1] if counts else 24
        for c in np.rint(np.geomspace(start,end,n+1)[1:]).astype(int):
            counts.append(max(int(c),counts[-1]+1 if counts else 24))
        assert counts[-1]==end
    assert len(counts)==1144 and len(set(counts))==1144 and counts[983]==11182
    return np.array(counts)
def run(log,raw,native,mode,source):
    parent=HERE/'runs'/source
    assert parent.resolve().is_relative_to(HERE/'runs')
    if mode in ('probe','baseline','early'):
        meta=json.loads((parent/'run.json').read_text())
        parent_hash=digest(parent/'state.json')
        assert parent_hash==meta['state_sha256']
        z=states.read(parent)
        u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
        th=angles(u,e)
        assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-u))<1e-11
        locked=np.zeros_like(th,bool)
        counts=batches(th.size,1)
        if mode=='probe': counts=counts[np.rint(np.linspace(0,319,64)).astype(int)]
        if mode=='early':
            assert w.shape==(11,127,37)
            counts=early_schedule()
    else:
        assert mode in ('relock','focus')
        folder='w160' if mode=='focus' else 'final'
        parent_hash=digest(parent/folder/'state.json')
        assert json.loads((parent/'report.json').read_text())['hashes'][folder]==parent_hash
        z=states.read(parent/folder)
        th,w,e,locked=(z[k] for k in ('theta','w','edges','locked'))
        tie=np.arange(1397).reshape(11,127)
        if mode=='relock':
            locked[:]=False
            counts=batches(104775,2)
        else:
            counts=np.rint(np.r_[np.geomspace(locked.sum(),.14*locked.size,165)[1:],np.geomspace(.14,.46,61)[1:]*locked.size,
                     np.geomspace(.46,1.,37)[1:]*locked.size]).astype(int)
    assert w.shape in ((11,127,37),(9,127,48)) and len(set(counts))==len(counts) and counts[-1]==th.size
    assert np.array_equal(e,states.read(HERE/'runs'/('start137' if len(w)==11 else 'start9'))['edges'])
    eng=Guided(raw,tie,e,w.shape[-1],native,log)
    eng.next_dual=10**9;eng.replay_radius2=.0009
    eng.setmode(True);eng.free.fill_(True)
    sub=splitmass(e);prev=int(locked.sum())
    protect=locked.copy();original=th[protect].copy()
    if mode in ('relock','focus'):
        for steps,rate in ([(360,.045),(640,.012)] if mode=='relock' else [(1500,.003),(1700,.003)]):
            h=angular_costs(th,w,e,sub)
            cutoff=np.partition(h.ravel(),-2231)[-2231] if mode=='relock' else np.percentile(h[~locked],99.8)
            ratio=h/(h+max(1.e-30,cutoff))
            eng.guide.copy_(gpu(rate*h*ratio**2*(~locked)))
            th,w,n=eng.solve(th,w,steps,'settle',locked=locked)
            log('settle',steps=n,rate=rate,locked=prev,fit_mHa=eng.full(eng.x)[1])
    ledger=[];hashes={};states_at={}
    for j,c in enumerate(counts,1):
        count=int(c)
        h=angular_costs(th,w,e,sub)
        near=np.rint(th/STEP)
        delta=np.minimum(.5,abs(th/STEP-near))
        conf={'relock':.72,'focus':.54}.get(mode,.64)
        pr=h*((1.025 if mode=='focus' else 1.03)-2.*delta)**conf
        pr[locked]=-1.
        assert count>prev
        ix=np.argpartition(-pr.ravel(),count-prev-1)[:count-prev]
        tau=pr.ravel()[ix].min()
        locked.ravel()[ix]=True
        th[locked]=near[locked]*STEP
        prev=count
        if mode in ('relock','focus'):
            frac=count/locked.size
            ratio=h/(h+max(tau,1.e-20))
            if mode=='relock':
                rate=np.clip(.007*(frac/.02)**.64,.001,.085)*ratio**2
                budget=90 if j<=70 else (146 if j<=245 else 88)
            else:
                rate=np.clip(.012*(frac/.02)**.82,.002,.2)*ratio**1.5
                budget=226 if j<=164 else (130 if j<=224 else 86)
            eng.guide.copy_(gpu(rate*h*(~locked)))
        else:
            eng.set_guide(h,locked,tau)
            if mode=='probe': budget=68 if j<=46 else 54
            elif mode=='early': budget=148 if j<=48 else (114 if j<=984 else 80)
            else: budget=165 if j<=12 else (125 if j<=246 else 80)
        if j==len(counts):budget={'probe':450,'focus':1000}.get(mode,650)
        th,w,it=eng.solve(th,w,budget,mode,locked=locked,beta=1e-5,check=j==1 and mode not in ('focus','relock'))
        row=dict(wave=j,locked=count,budget=budget,it=it,steps=eng.accepted)
        key=None
        if count==th.size:key='final'
        elif mode in ('baseline','early') and (count in points or (len(w)==9 and j in [60,120,180,240,270])):key='n'+str(count)
        elif mode=='relock' and j==160:key='w160'
        if key or j==1 or j%40==0:
            row.update(fit_mHa=eng.full(eng.x)[1])
            if key:
                assert np.array_equal(th[protect],original) and int(locked.sum())==count
                assert np.max(abs(th[locked]/STEP-np.rint(th[locked]/STEP)))<1.e-9
                hashes[key]=states.save(log.path/key,theta=th,w=w,edges=e,locked=locked)
                states_at[key]=j
                row.update(state=key,sha256=hashes[key])
            log('wave',stage=True,**row)
        ledger.append(row)
    assert locked.all()
    return dict(source=source,source_state=parent_hash,mode=mode,shape=list(w.shape),beta=1e-5,
          accepted=eng.accepted,evals=eng.calls,waves=len(counts),hashes=hashes,states_at=states_at,ledger=ledger)
if __name__=='__main__':job(sys.argv[1],run,*sys.argv[2:])

