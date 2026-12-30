# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# Astra 98. Two shapes, same physical schedule. Changes in locks98.py.
# SPDX-License-Identifier: Apache-2.0
"""Astra 96. Adapted from the #83 relock and focus schedules. No hard follower constraint here."""
from device92 import *
from apex import STEP,dm,words,angles,splitmass,json
from guided94 import Guided,angular_costs,batches
waves=(240,488,736,984,1044,1144)
def early_schedule(size):
    # Preserve the six fractions of the original grid, along with budgets and wave counts.
    points=np.rint(np.array([332,1072,3462,11182,25008,104775])*(size/104775.)).astype(int)
    # Keep every requested checkpoint exact. Geometric spacing away from the single-word floor.
    counts=[]
    for end,n in zip(points,(240,248,248,248,60,100)):
        start=counts[-1] if counts else 24
        for c in np.rint(np.geomspace(start,end,n+1)[1:]).astype(int):
            counts.append(max(int(c),counts[-1]+1 if counts else 24))
        assert counts[-1]==end
    assert len(counts)==1144 and len(set(counts))==1144 and counts[983]==points[3]
    return np.array(counts)
def run(log,raw,native,mode,source):
    parent=HERE/'runs'/source
    assert parent.resolve().is_relative_to(HERE/'runs')
    assert mode in ('probe','early')
    meta=json.loads((parent/'run.json').read_text())
    parent_hash=digest(parent/'state.json')
    assert parent_hash==meta['state_sha256'] and meta['rewrite']['transitions']==14
    z=states.read(parent)
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    th=angles(u,e)
    assert np.max(abs(dm.reconstruct_u_vectors(th/np.pi,e)-u))<1e-11
    locked=np.zeros_like(th,bool)
    counts=batches(th.size,1)[np.rint(np.linspace(0,319,64)).astype(int)] if mode=='probe' else early_schedule(th.size)
    assert len(set(counts))==len(counts) and counts[-1]==th.size
    eng=Guided(raw,tie,e,w.shape[-1],native,log)
    eng.next_dual=10**9;eng.replay_radius2=.0009
    eng.setmode(True);eng.free.fill_(True)
    sub=splitmass(e);prev=int(locked.sum())
    protect=locked.copy();original=th[protect].copy()
    ledger=[];hashes={};states_at={}
    for j,c in enumerate(counts,1):
        count=int(c)
        h=angular_costs(th,w,e,sub)
        near=np.rint(th/STEP)
        delta=np.minimum(.5,abs(th/STEP-near))
        conf=.64
        pr=h*(1.03-2.*delta)**conf
        pr[locked]=-1.
        assert count>prev
        ix=np.argpartition(-pr.ravel(),count-prev-1)[:count-prev]
        tau=pr.ravel()[ix].min()
        locked.ravel()[ix]=True
        th[locked]=near[locked]*STEP
        prev=count
        eng.set_guide(h,locked,tau)
        if mode=='probe': budget=68 if j<=46 else 54
        else:budget=148 if j<=48 else (114 if j<=984 else 80)
        if j==len(counts):budget=450 if mode=='probe' else 650
        th,w,it=eng.solve(th,w,budget,mode,locked=locked,beta=1e-5,check=j==1)
        row=dict(wave=j,locked=count,budget=budget,it=it,steps=eng.accepted)
        key=None
        if count==th.size:key='final'
        elif mode=='early' and j in waves:key='w'+str(j)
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

