# SPDX-License-Identifier: Apache-2.0
"""#113 adaptation of #98 block refit, discrete relaxation and coupled repair.
The suffix and its entering batch stay fixed throughout the relaxation."""
import os
import numpy as np
from pathlib import Path
from follow100 import enforce,validate
from common import ROOT,save,sha,log
from lambda_floor_polish import read
def relax(p,path,dest,n,cycles=3):
    from followers import Grid,costs,cpu
    import recover as re
    import coupled as co
    from fine4 import write_state
    from table import audit
    data,u,w,o,one=read(path)
    e=data['tree_edges']
    q=data['angle_words'].astype('u1')
    assert int(data['brot'])==7
    raw=re.rawmodel(e)
    grid=Grid(p,q[76:],w,e)
    _,h=costs(grid,q[:76],o)
    del grid
    q=enforce(q,h,n)
    locked=5*(14-n)
    original=q[:,locked:].copy()
    # Restrict free angular updates to the existing signed chart per lane.
    grid=Grid(p,q[76:],w,e)
    grid.canonical=True
    grid.mid=(((grid.q.long()>>5)^(grid.q.long()>>6))&1)*64
    grid.forbid[:,locked:]=True
    for j in range(cycles):
        grid.refit(6)
        for k in range(8 if j==0 else 5):grid.sweep(k%2==1)
    grid.refit(8)
    q[76:]=(np.rint(cpu(grid.q))%128).astype('u1')
    w=cpu(grid.w)
    del grid
    # Correct the continuous weights and restore offsets for this exact grid.
    u=co.decode(q[76:],e).reshape(*w.shape[:2],76)
    p.chem.prev=None
    w,o,_=p.chem.correct(u,w)
    os.environ['COUPLED_GPU']='1'
    dest=Path(dest)
    dest.mkdir(parents=True,exist_ok=True)
    records=[]
    def record(label):
        assert np.array_equal(q[:,locked:],original)
        rank=validate(q,n)
        metrics=re.screen(raw,q,e,w,o)
        if not all(np.isfinite(list(metrics.values()))):raise ArithmeticError(metrics)
        out=dest/(label+'.npz')
        write_state(out,U=u,W=w,H2_I=o+w.sum(1),tree_edges=e,angle_words=q,brot=7,**p.chem.fixed)
        records.append(dict(path=out.name,sha256=sha(out),rank=rank,metrics=metrics))
        log('follow100',count=n,label=label,**metrics)
    record('block')
    for j,eta in enumerate((1.2e-6,3e-7,1.e-7)):
        # All edits to the one-body prefix are outside the constrained transitions.
        y=co.tensor(u,w)
        H=raw.base-co.unpack(o.ravel()@y)
        q[:76],_,_=co.polish_one(H,q[:76],e,rounds=10,protected=np.arange(75)>=locked)
        w,o=co.gap_retract(raw,y,w,o)
        w,o,_=co.fit(raw,q,w,o,305,12.,eta,.01983)
        record('joint'+str(j))
    def order(row):
        m=row['metrics']
        return (max(m['e1_mHa'],m['e2_mHa'])>20 or m['E_gap']<=3.914898 or m['Lambda']<=49,
                max(m['e1_mHa'],m['e2_mHa']),m['lambda_eff'])
    best=min(records,key=order)
    save(dest/'follower.json',dict(records=records,best=best,source=sha(path)))
    return dest/best['path']

