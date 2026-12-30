# SPDX-License-Identifier: Apache-2.0
"""One 60k L-BFGS continuation. The two independent polish trajectories reset history."""
from device92 import *
from apex import json
def run(log,raw,native):
    data=HERE/'runs/start77'
    seed=digest(data/'state.json')
    assert seed=='c136826c265a7355557d3de838e8c561b04b76c4c6aceca417a03f79789d2d1e'
    z=states.read(data)
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    eng=Engine(raw,tie,e,w.shape[-1],native,log,cone=False)
    eng.next_dual=10**9
    eng.replay_radius2=.0009
    records=[]
    start=clock()
    def snap(it):
        if it%5000:return
        if it not in [15000,30000,45000,50000,60000]:
            log('progress',stage=True,steps=77000+it,fit=eng.full(eng.x)[1]);return
        record('k'+str(77+it//1000),seed,it,0.,77000+it)
    def record(name,source,steps,gamma,total):
        a,b=eng.state()
        path=log.path/name
        h=states.save(path,u=a,w=b,edges=e,tie=tie)
        r=dict(folder=name,source=source,steps=total,delta=steps,state_sha256=h,shape=list(w.shape),gamma=gamma,beta=1e-5,
          cone=False,seed=42,calls=eng.calls,target_mHa=eng.full(eng.x)[1],seconds=clock()-start)
        savejson(path/'run.json',r)
        records.append(r);log('checkpoint',stage=True,**r)
    eng.snapshot96=snap
    _,_,n=eng.solve(u,w,60000,'depth96',gamma=0.,beta=1e-5)
    assert n==60000
    del eng.snapshot96
    for base,gamma,suffix in [(127,0.,'reset'),(127,8.0319e-6,'flat'),(137,8.0319e-6,'flat')]:
        path=log.path/('k'+str(base))
        z=states.read(path)
        start=clock()
        eng.accepted=eng.calls=0
        _,_,n=eng.solve(z['u'],z['w'],10000,suffix,gamma=gamma,beta=1e-5)
        assert n==10000
        record('k'+str(base+10)+suffix,digest(path/'state.json'),n,gamma,base*1000+n)
    return dict(records=records)
if __name__=='__main__':job('depth',run)

