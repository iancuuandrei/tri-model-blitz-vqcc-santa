# SPDX-License-Identifier: Apache-2.0
from whiten import *
def trial():
    M,A,G,D=setup()
    src='long-continuous'
    f=np.load(src+'.npz');U,W,O=f['V'],f['W'],f['O']
    chosen,meta=trees(U,W,O,A,M,src)
    D/=np.linalg.norm(D)
    tests=[(chosen,'screen1','price',1.05,.0015,Seven),
           ('absolute','screen2','reduced',1.25,.0005,Transport),
           ('anticor15','screen3','price',.84,.00015,Transport)]
    screen=[]
    for tr,name,order,power,reg,cls in tests:
        E=np.array(meta[tr]['edges'])
        err=run_q(U,W,M,D,E,name,'screen',order,power,reg,cls)
        screen.append(err)
        gc.collect();t.cuda.empty_cache()
    idx=int(np.argmin(screen))
    tr,name,order,power,reg,cls=tests[idx]
    print('winner',idx,tr,name,order,power,reg,cls.__name__,flush=True)
    spec=dict(tr=tr,screen=name,order=order,power=power,reg=reg,preconditioner=cls.__name__,errors=screen)
    Path('selection.json').write_text(json.dumps(spec,indent=2))
    E=np.array(meta[tr]['edges'])
    run_q(U,W,M,D,E,'round7','full',order,power,reg,cls)
    gc.collect();t.cuda.empty_cache()
    from polish import optimize
    optimize('round7','edit7',7,1.15e-5)
    print('peak',t.cuda.max_memory_reserved(),flush=True)
if __name__=='__main__':trial()
