# SPDX-License-Identifier: Apache-2.0
"""Unit and exact-arithmetic cross checks. The official CLI independently reloads FeMoCo."""
import json
from pathlib import Path
import numpy as np
from chem import *
from finish import signed,metrics,one
from train import T,arr,cpu,Objective,chart,D
from rank2 import Grid,test_update

def run():
    report={}
    f=np.load('guarded.npz')
    t=f['angle_words'].astype(float)*step; w=f['W']; edges=f['tree_edges']
    ref=problem();u=decode(t,edges); h=ref['G']
    ut=u[N:].reshape(*w.shape[:2],N)
    t=t[N:].reshape(*w.shape[:2],N-1)
    rng=np.random.default_rng(231)
    for name,g in [('signed',None),('variable',rng.integers(2,size=t.shape))]:
        encoded=signed(ut,edges,g)
        change=float(np.max(abs(pack(decode(encoded*step,edges))-pack(ut))))
        assert change<1e-12
        report['gauge_'+name]=change
    r,b,k=1,29,44
    proposal=t[r,b].copy();proposal[k]+=step
    err=float(test_update(ut,w,h,r,b,decode(proposal,edges)))
    assert err<2.e-13
    report['rank_two_max_abs']=err
    G=arr(h); grid=Grid(edges,G)
    z,allv=grid.variants(T.tensor(f['angle_words'][N:N+7],dtype=T.int64,device=D))
    t0=t[0,:7]
    probes=np.repeat(t0[:,None,:],150,axis=1)
    probes[:,np.arange(150),np.arange(150)//2]+=np.tile([-step,step],75)
    variant_error=float(np.max(abs(cpu(allv)-decode(probes,edges))))
    assert variant_error<2.e-6
    report['all_1050_neighbors_max_abs']=variant_error
    # In a displaced fit away from stationary points, compare PyTorch's
    # reverse-mode gradient to a central difference of a float64 objective.
    th=t+rng.normal(size=t.shape)*.003
    obj=Objective(G,th,w,edges,np.ones_like(t,bool),0.,0.)
    (val,_),grad=obj(obj.z)
    gg=cpu(grad)
    def loss(vec):
        a,b=obj.values(arr(vec))
        return .25*exact(decode(cpu(a),edges),cpu(b),h)**2
    for name,sl in [('W',slice(0,w.size)),('theta',slice(w.size,None))]:
        vec=np.zeros_like(gg); vec[sl]=gg[sl];vec/=np.linalg.norm(vec)
        eps=2.e-5
        pred=gg@vec
        finite=(loss(vec*eps)-loss(-vec*eps))/(2*eps)
        relerr=float(abs(finite-pred)/max(abs(pred),1.e-16))
        report['reverse_'+name]=dict(pred=float(pred),finite=float(finite),relative_error=relerr)
        assert relerr<.025
    print(json.dumps(report,indent=2))
    Path('checks.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':run()
