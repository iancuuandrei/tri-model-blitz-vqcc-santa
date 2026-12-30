# SPDX-License-Identifier: Apache-2.0
"""Chain-constrained GPU continuation. The chart includes the planted pi shifts."""
import numpy as np
from apex import HERE, STEP, gpu, splitmass, digest, layout, savejson, tensor, decode
from quantize import Guided
from relock import angular_costs
from v5_guided import guided_class
from tables import Checks
import chain, states, json
from orientation import canonical,planted_shift
from codes import signed

def fixed_project(theta,h,locked,T,chains,off):
    a=theta/STEP-off
    near=np.rint(a).clip(-32,31)
    assert np.max(abs(a[locked]-near[locked]),initial=0.)<1.e-8
    q=(near%128).astype('u1')
    hh=np.where(locked,1.e50,h)
    g=np.where(locked,0.,2*hh*(near-a))
    x,_,_=chain.project(q,g,hh,chains,T)
    assert np.array_equal(q[locked],x[locked])
    return x

def joint(raw,native,log,name,source,steps='150',style='normal'):
    prev=log.path.parent/source
    report=json.loads((prev/'report.json').read_text())
    assert digest(prev/'grid'/'state.json')==report['state']
    assert digest(prev/'plans.json')==report['plan_sha256']
    meta=json.loads((prev/'plans.json').read_text())
    z=states.read(prev/'grid')
    tree,x,w,o=[z[k] for k in ('tree','x','w','o')]
    parent=next(p for p in HERE.glob('submission_base_'+'_'.join(map(str,w.shape))+'*.npz') if digest(p)==meta['parent'])
    assert digest(parent)==meta['parent']==report['parent']
    tie=layout(len(w))[0]
    sub=splitmass(tree)
    T=np.array(meta['labels'][76:],'u2')
    chain.check(x,meta['plans'])
    off=planted_shift(len(x))[76:]
    th=(signed(x[76:])+off)*STEP
    locked=np.zeros_like(th,bool)
    eng=guided_class(Guided,gpu)(raw,tie,tree,w.shape[2],native,log)
    eng.replay_radius2=.0009
    h=angular_costs(th,w,tree,sub)
    stiff=h>np.quantile(h,.72)
    schedule=(.18,.32,.6,1.05,1.8,3.2) if style=='normal' else (.038,.066,.12,.20,.32,.56,.91,1.6,2.4,4.)
    for it,rho in enumerate(schedule):
        h=angular_costs(th,w,tree,sub)
        z=fixed_project(th,h,locked,T,meta['chains'],off)
        target=(signed(z)+off)*STEP
        eng.bind(target,rho*h*np.where(stiff,6.,1.)*(~locked))
        th,w,_=eng.solve(th,w,int(steps),'chain_prox',locked=locked,check=it==0)
        cand=fixed_project(th,angular_costs(th,w,tree,sub),locked,T,meta['chains'],off)
        chain.check(cand,meta['plans'],76)
        y=tensor(decode(cand^off,tree),w,tie)
        log('hard_wave',wave=it,e2_mHa=1000*np.linalg.norm(y.T@y-raw.M),
            changed=int((cand!=x[76:]).sum()),locked=int(locked.sum()))
        if it>=len(schedule)-4:
            remaining=int((~locked).sum())
            n=remaining if it==len(schedule)-1 else int(.32*remaining)
            ids=np.argsort(np.where(locked,-1.,h).ravel(),kind='stable')[::-1][:n]
            locked.ravel()[ids]=True
            th[locked]=((signed(cand)+off)*STEP)[locked]
    assert locked.all()
    eng.bind(th,np.zeros_like(th))
    th,w,_=eng.solve(th,w,max(450,int(steps)),'chain_weights',locked=locked)
    assert np.array_equal((np.rint(th/STEP-off)%128).astype('u1'),cand)
    x[76:]=cand
    chain.check(x,meta['plans'])
    q=canonical(x,tree,planted_shift(len(x)))
    y=tensor(decode(q[76:],tree),w,tie)
    o,_=raw.offsets(y,w,steps=1100)
    with Checks(log) as reader:
        rec=reader.trial(eng,'relock_chain',q[76:],w,q[:76],o)
    state=states.save(log.path/'grid',tree=tree,x=x,w=w,o=o)
    savejson(log.path/'plans.json',meta)
    return dict(status='joint',state=state,source=source,parent=meta['parent'],
                plan_sha256=digest(log.path/'plans.json'),followers=len(meta['plans']),
                provisional_one_body=True,e2_mHa=rec['official']['error_2']*1000,
                accepted=eng.accepted,candidate_sha256=rec['archive_sha256'])

