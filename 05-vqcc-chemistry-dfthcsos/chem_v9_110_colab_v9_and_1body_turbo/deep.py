# SPDX-License-Identifier: Apache-2.0
"""Higher budget trials at the bottleneck and its 20-relation controls."""
from sweep import *
from replay import evaluate_one,args
from onebody_residue import lock
from pathlib import Path
out=Path('deep')
out.mkdir(exist_ok=True)
def run(name,k,mixed,rounds=240):
    path=f'{name}_joint_{"mixed" if mixed else "mod2"}_{k}'
    if (out/(path+'.json')).exists():return
    data,u,w,o,one=read(Path('polish')/(name+'.npz'))
    base,g0=context()
    y=factors(u,w)
    H=hprime(y,o,base)
    car=banks(76)
    with np.load(Path('sweep')/(path+'.npz')) as z:
        e=z['edges'];lev=z['levels']
    q,off,info=solve_one(H,e,car,lev,w,o,y,g0,seed=k+104,rounds=rounds,rotate=True,limit=46.95)
    del y
    dest=out/(path+'.npz')
    np.savez(dest,words=q.astype(np.uint8),edges=e,levels=lev,carrier=car,native_offset=off,H2_I=off+w.sum(1))
    js=dest.with_suffix('.json')
    info.update(rounds=rounds)
    js.write_text(json.dumps(info,indent=2))
    info['replay']=evaluate_one(data,u,w,args(u,w,o)[-1],dest)
    js.write_text(json.dumps(info,indent=2))
    print(path,info['e1_mHa'],info['lambda_eff'],flush=True)
for name,k,mix in [('60',40,False),('60',20,False),('60',20,True),('100',20,False),('100',40,False),('60',30,False)]:
    run(name,k,mix)
