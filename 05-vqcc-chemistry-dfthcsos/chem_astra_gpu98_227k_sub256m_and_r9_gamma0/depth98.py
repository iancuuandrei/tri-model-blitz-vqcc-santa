# SPDX-License-Identifier: Apache-2.0
"""Astra 98. Two continuous extensions of hash-pinned cold states, adapted from #96."""
from device92 import *
from apex import json
def run(log,raw,native,rank):
    branch='start137' if rank==11 else 'start9'
    data=HERE/'runs'/branch
    seed=digest(data/'state.json')
    assert seed=={11:'f3a9915bb4bba99db8f98992def6aa5ec87070e1eee95856c5befe65c47b65d4',9:'b6432a28192acc6ca55cfead6e4721aee7215753533f3d70287157f51a0bdc77'}[rank]
    meta=json.loads((data/'cpu.json').read_text())
    assert meta['state_sha256']==seed and abs(meta['e_c_mHa']-meta['expected_mHa'])<1e-7
    z=states.read(data)
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    eng=Engine(raw,tie,e,w.shape[-1],native,log,cone=False)
    eng.next_dual=10**9
    eng.replay_radius2=.0009
    base=meta['steps']
    budget=90000 if rank==11 else 75000
    records=[]
    start=clock()
    def snap(it):
        if it%5000:return
        if it%15000 and not (rank==11 and it==80000):
            log('progress',stage=True,steps=base+it,fit=eng.full(eng.x)[1]);return
        record('k'+str((base+it)//1000),seed,it,base+it)
    def record(name,source,steps,total):
        a,b=eng.state()
        path=log.path/name
        h=states.save(path,u=a,w=b,edges=e,tie=tie)
        r=dict(folder=name,source=source,steps=total,delta=steps,state_sha256=h,shape=list(w.shape),gamma=0.,beta=1e-5,
          cone=False,seed=42,calls=eng.calls,target_mHa=eng.full(eng.x)[1],seconds=clock()-start)
        savejson(path/'run.json',r)
        records.append(r);log('checkpoint',stage=True,**r)
    eng.snapshot96=snap
    _,_,n=eng.solve(u,w,budget,'depth98',gamma=0.,beta=1e-5)
    assert n==budget
    del eng.snapshot96
    if rank==11:
        path=log.path/'k217'
        z=states.read(path)
        start=clock()
        eng.accepted=eng.calls=0
        _,_,n=eng.solve(z['u'],z['w'],10000,'reset',gamma=0.,beta=1e-5)
        assert n==10000
        record('k227reset',digest(path/'state.json'),n,227000)
    return dict(records=records,drift_mHa=eng.drift)
if __name__=='__main__':job(sys.argv[1],run,int(sys.argv[2]))
