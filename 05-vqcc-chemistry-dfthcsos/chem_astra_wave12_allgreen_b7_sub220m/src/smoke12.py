# SPDX-License-Identifier: Apache-2.0
"""Unit tests for wire layout and the WF stride constraints, synthetic data only."""
import numpy as np
from raw import ref
from angles import edges,from_words
from onebody import polish
from topology import decode_on
from packing12 import assign,bands,map9
from parity import incoming
from pathlib import Path
if __name__=='__main__':
    rng=np.random.default_rng(576)
    for count,R in [(1600,12),(1727,13)]:
        q=rng.integers(0,128,(count,75))
        v=decode_on(q,edges)
        w=rng.normal(size=(R,127,33))*.01
        np.savez('fixture'+str(count)+'.npz',angle_words=q,tree_edges=edges,U=v[76:].reshape(R,127,76),W=w,H2_I=w.sum(1),brot=7,**ref.load_fixed_shifts())
        h,l=map9(count)
        assert np.unique(9*h+l).size==count
        ans=assign(q,incoming(q,edges),np.ones(count),np.ones(count),bands(R,127),[4,6,8,10,12,14],4,3)
        print(count,ans[0],ans[-1]['live'])
    J=6
    stride=np.r_[np.full(30,2),np.full(39,4),np.full(6,8)]
    q=(q[:76]//stride*stride+rng.integers(0,8,(76,J))[:,np.arange(75)%J]%stride)
    H=rng.normal(size=(76,76));H=H+H.T
    z,e=polish(H,q,7,steps=4,stride=stride,slots=J)
    for j in range(J):
        for bit in (1,2,4):
            x=z[:,j::J][:,stride[j::J]>bit]
            if x.shape[-1]:assert np.all((x&bit)==(x[:,:1]&bit))
    assert np.any(q!=z)
    print('block test OK',e)

