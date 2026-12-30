# SPDX-License-Identifier: Apache-2.0
"""Astra 101. Adapted from depth98.py. Signed uninterrupted trajectory per launch."""
from device92 import *
from apex import json
def run(log,raw,native,source,budget):
    data=HERE/'runs'/source
    meta=json.loads((data/'cpu.json').read_text())
    seed=digest(data/'state.json')
    assert meta['state_sha256']==seed
    pre=json.loads((HERE/'preflight.json').read_text())
    assert pre['cache']==digest(CACHE)
    if source.startswith('start'):
        assert seed==pre['states'][source[5:]] and abs(meta['e_c_mHa']-meta['expected_mHa'])<1e-7
    z=states.read(data)
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    assert w.shape in ((10,127,43),(9,127,48),(10,127,41),(9,127,45))
    eng=Engine(raw,tie,e,w.shape[-1],native,log,cone=False)
    eng.next_dual=10**9
    eng.replay_radius2=.0009
    base=meta['steps']
    records=[]
    start=clock()
    def snap(it):
        if it%5000 and it!=budget:return
        if it%15000 and it!=budget:
            log('progress',stage=True,steps=base+it,fit=eng.full(eng.x)[1]);return
        name='k'+str((base+it)//1000)
        a,b=eng.state()
        path=log.path/name
        h=states.save(path,u=a,w=b,edges=e,tie=tie)
        r=dict(folder=name,source=seed,steps=base+it,delta=it,state_sha256=h,shape=list(w.shape),gamma=0.,beta=1e-5,
          cone=False,seed=42,calls=eng.calls,target_mHa=eng.full(eng.x)[1],seconds=clock()-start)
        savejson(path/'run.json',r)
        records.append(r);log('checkpoint',stage=True,**r)
    eng.snapshot96=snap
    _,_,n=eng.solve(u,w,budget,'depth101',gamma=0.,beta=1e-5)
    assert n==budget==records[-1]['delta']
    del eng.snapshot96
    return dict(records=records,drift_mHa=eng.drift)
if __name__=='__main__':job(sys.argv[1],run,sys.argv[2],int(sys.argv[3]))
