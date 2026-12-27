# SPDX-License-Identifier: Apache-2.0
"""Exact dead-branch completion and complementary-support Gray tour."""
import numpy as np
from pathlib import Path
import json
from normalize import decode
from route import tour
def arrange(source,save):
    with np.load(source) as d:
        params=dict(d)
    z=params['angle_words'].copy()
    e=params['tree_edges']
    raw,live,amp=decode(z,e,10,True)
    # Align quarters by their dead subtrees before reducing Gray-cycle distance.
    # Within each group, put the rows with most holes in the first column
    # then fill the other columns by minimizing coincident holes.
    from scipy.optimize import linear_sum_assignment
    perm=np.arange(len(z))
    for start in range(0,len(z),1):
        if start!=0 and (start<76 or (start-76)%60):continue
        n=76 if start==0 else 60
        ids=np.arange(start,start+n)
        h=(~live[ids]).astype(int)
        idx=np.argsort(-h.sum(1),kind='stable')
        faces=idx.reshape(4,-1).copy()
        cost=h[faces[0]].copy()
        for f in range(1,4):
            _,j=linear_sum_assignment(cost@h[faces[f]].T)
            faces[f]=faces[f,j]
            cost+=h[faces[f]]
        perm[ids]=start+faces.T.ravel()
    z=z[perm];live=live[perm]
    prior=z.copy()
    # Among all four row values copy one required neighbor on dead subtrees.
    for i in range(4):
        ix=np.arange(i,len(z),4)
        other=(ix//4)*4+((i+1)%4)
        z[ix]=np.where(live[ix],z[ix],z[other])
    assert np.array_equal(raw[perm],decode(z,e,10,True)[0])
    faces=np.arange(4096).reshape(1024,4)
    route,stats=tour(z,faces,3)
    perm=perm[route];z=z[route]
    idx=(perm[76:]-76).reshape(65,60)
    assert np.all(idx//60==np.arange(65)[:,None])
    params['W']=params['W'].reshape(-1,params['W'].shape[2])[idx]
    params['U']=params['U'].reshape(-1,76)[idx]
    params['angle_words']=z
    tag=Path(save).stem
    stats.update(unreachable=int(np.sum(~live)),changed=int(np.sum(z!=prior[route])),source=str(source))
    print(stats)
    np.savez(save,**params)
    Path(save).with_suffix('.route.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':
    import sys
    arrange(*sys.argv[1:])
