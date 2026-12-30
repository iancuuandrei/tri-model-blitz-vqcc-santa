# SPDX-License-Identifier: Apache-2.0
"""Astra 102, adapted from the uninterrupted signed depth101 schedule. One CPU reader."""
from device92 import *
from apex import json
def run(log,raw,native,source,budget):
    inputs=HERE/'inputs/b95' if source=='b95' else HERE/'runs'/source
    meta=json.loads((inputs/'cpu.json').read_text())
    seed=digest(inputs/'state.json')
    assert meta['state_sha256']==seed
    base=meta['steps']
    assert (base,budget) in [(30000,70000),(100000,75000)]
    if base==30000:
        assert seed=='b8778722eb1c8dcf07cdda78863ce687cdf844661cee82257a37f1a09fa0e751'
    else: assert meta['e_c_mHa']<=12.10
    assert digest(CACHE)==json.loads((HERE/'pins.json').read_text())['cache']
    z=states.read(inputs)
    u,w,e,tie=(z[k] for k in ('u','w','edges','tie'))
    assert w.shape==(15,95,29)
    apex.B=95
    eng=Engine(raw,tie,e,w.shape[-1],native,log,cone=False)
    eng.next_dual=10**9
    eng.replay_radius2=.0009
    eng.zero_gamma95=True
    records=[]
    start=clock()
    proc=None
    def snap(it):
        nonlocal proc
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
        del a,b
        gc.collect()
        if proc is None:
            proc=subprocess.Popen([sys.executable,'-B','-u',str(HERE/'b95check.py'),log.path.name,str((budget+14999)//15000)],
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='-1'))
    eng.snapshot96=snap
    try:
        _,_,n=eng.solve(u,w,budget,'signed102',gamma=0.,beta=1e-5,check=True)
        assert n==budget==records[-1]['delta']
    finally:
        del eng.snapshot96
        (log.path/'finished.txt').write_text(str(len(records)))
        if proc is not None:assert proc.wait()==0
    return dict(records=records,drift_mHa=eng.drift)
if __name__=='__main__':job(sys.argv[1],run,sys.argv[2],int(sys.argv[3]))
