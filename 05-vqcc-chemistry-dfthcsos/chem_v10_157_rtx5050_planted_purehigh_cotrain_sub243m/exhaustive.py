# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual tensor implementation on CPU against a scalar exhaustive search."""
import os
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from train import *
from types import SimpleNamespace
def test(tag):
    name,s,mid=grids.spec(tag)
    n=len(mid)-76
    rng=np.random.default_rng(42)
    v=t.from_numpy(mid[76:]+rng.uniform(-32,32,(n,75)))
    h=t.from_numpy(rng.uniform(.0001,1,(n,75)))
    a=SimpleNamespace(n=n,tag=tag,pstart=np.flatnonzero(s>1)[0].item(),stride=t.from_numpy(s.astype(float)),off=t.arange(s.max(),dtype=t.float64)[:,None,None],bank=(t.arange(n)+76)//16,mid=t.from_numpy(mid[76:]),updated=0,shared=tag.startswith('shared'),active=t.ones_like(v,dtype=t.bool),dither=t.zeros_like(v),hbanks=(n+91)//16)
    Planted.choose(a,v,h)
    old=a.dither.clone()
    tested=0
    for b in (4,5,13,35,a.hbanks-1):
        ids=np.where((np.arange(n)+76)//16==b)[0]
        for k in range(a.pstart,75):
            ix=np.arange(a.pstart+k%5,75,5) if a.shared else np.array([k])
            vec=(v.numpy()-mid[76:])[np.ix_(ids,ix)]
            weight=h.numpy()[np.ix_(ids,ix)]
            costs=[np.sum(weight*(np.clip(np.rint((vec-r)/s[k]),-32/s[k],32/s[k]-1)*s[k]+r-vec)**2) for r in range(s[k])]
            assert (old[ids,k]==np.argmin(costs)).all()
            tested+=1
    a.active[::19,::2]=False
    v+=t.randn_like(v)*4
    Planted.choose(a,v,h)
    assert (a.dither[~a.active]==old[~a.active]).all()
    assert ((a.dither[1:]==a.dither[:-1])|(a.bank[1:]!=a.bank[:-1])[:,None]).all()
    return dict(tag=tag,tested_banks_times_edges=tested,peak_rss=peak())
records=[test(tag) for tag in ('P7_m16_35','P9_mix_35','P11_sota_35','P7_m16_12','shared7_37')]
save('checks/grid_exhaustive.json',records)
print(records)
