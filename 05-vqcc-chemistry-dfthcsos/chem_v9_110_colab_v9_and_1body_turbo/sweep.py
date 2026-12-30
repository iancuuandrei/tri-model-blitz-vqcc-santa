# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import numpy as np,sys,json,time
from joint_tree_1body import *
from lambda_floor_polish import read
from guard import peak
names=['60','100','15_95_29','24_63_24']
def batch(name,kind,rounds):
    base,g0=context()
    data,u,w,o,_=read(Path('polish')/(name+'.npz'))
    y=factors(u,w)
    H=hprime(y,o,base)
    car=banks(76+np.prod(w.shape[:2]))
    orig=data.get('tree_edges')
    if orig is None:
        with np.load(ROOT/'checkpoints/100.npz') as z:orig=z['tree_edges']
    val,V=np.linalg.eigh(H)
    ref=orig[suffix_order(orig,(val**2)@chart(V.T,orig,car[:76])[1])]
    for k in (40,20,30,50,60,70):
        for mixed in (False,True):
            lev=layout(k,mixed)
            dest=Path('sweep')/f'{name}_{kind}_{"mixed" if mixed else "mod2"}_{k}'
            if dest.with_suffix('.json').exists():continue
            t=time.perf_counter()
            edge=ref
            if kind=='joint':
                score,parts,edge=choose(H,u,w,lev,car,seed=k+110)
            score,parts=price(H,u,w,edge,car,lev,.22)
            q,off,info=solve_one(H,edge,car[:76],lev,w,o,y,g0,seed=k+104,rounds=rounds,
                  rotate=(kind=='joint'),limit=max(46.95,metrics(H,w,o,g0)['lambda_eff']+.007))
            info.update(kind=kind,name=name,levels=lev.tolist(),profile='mixed' if mixed else 'mod2',k=k,
                        seconds=time.perf_counter()-t,peak=peak(),score=score,parts=parts,
                        rounds=rounds,delta_offset=float(np.linalg.norm(off-o)))
            np.savez(dest.with_suffix('.npz'),words=q.astype(np.uint8),edges=edge,levels=lev,carrier=car[:76],
                     native_offset=off,H2_I=off+w.sum(1))
            dest.with_suffix('.json').write_text(json.dumps(info,indent=2))
            print(dest,info['e1_mHa'],info['lambda_eff'],len(info['rotations']),info['seconds'],peak(),flush=True)
if __name__=='__main__':
    for kind in sys.argv[1].split(','):
        for name in names:batch(name,kind,int(sys.argv[2]))
