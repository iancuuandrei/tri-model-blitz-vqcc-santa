# SPDX-License-Identifier: Apache-2.0
"""Signed continuous experiment, independent resets and identical preconditioner timing."""
from device92 import *
from apex import tensor
def screen(log,raw,native,r,steps):
    data=HERE/'init'/str(r)
    if r==11:
        data=HERE.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D/probe/refined'
        assert digest(data/'state.json')=='9ca77d979d41050450ddfac165c171f584a37fb060d24f16ae5afcc7e5dc9ad4'
    z=states.read(data)
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    apex.B=w.shape[1]
    eng=Engine(raw,tie,e,w.shape[-1],native,log,cone=False)
    eng.next_dual=10**9
    eng.replay_radius2=.0009
    out=[]
    shared=0
    if r==22:
        # Controlled warm continuation. The five 15k-step paths share a
        # 10k-step signed prefix. Every suffix gets fresh L-BFGS memory.
        shared=10000
        eng.zero_gamma95=True
        eng.replay_radius2=.006
        u,w,n=eng.solve(u,w,shared,'signed-warm',gamma=0.,beta=1.e-6)
        assert n==shared
        h=states.save(log.path/'warm',u=u,w=w,tie=tie,edges=e)
        log('shared',stage=True,steps=n,beta=1.e-6,gamma=0.,cone=False,state_sha256=h,source=digest(data/'state.json'))
        eng.replay_radius2=.0009
    for bnum in (5,0,6,7,8):
        beta=10.**(-bnum) if bnum else 0.
        eng.accepted=eng.calls=eng.backtracks=eng.anchors=eng.direct_trials=0
        start=clock()
        a,v,it=eng.solve(u,w,steps-shared,'signed',gamma=0.,beta=beta)
        f=log.path/('b'+str(bnum))
        h=states.save(f,u=a,w=v,tie=tie,edges=e)
        row=dict(seed=42,source=digest(data/'state.json'),shape=list(w.shape),beta=beta,cone=False,gamma=0.,steps=it+shared,shared_steps=shared,branch_steps=it,calls=eng.calls,
          target_mHa=eng.full(eng.x)[1],state_sha256=h,seconds=clock()-start,folder=f.name)
        savejson(f/'run.json',row)
        out.append(row)
        log('endpoint',stage=True,**row)
    return dict(records=out)
if __name__=='__main__':
    r=int(sys.argv[1])
    job('signed'+str(r),screen,r,int(sys.argv[2]))
