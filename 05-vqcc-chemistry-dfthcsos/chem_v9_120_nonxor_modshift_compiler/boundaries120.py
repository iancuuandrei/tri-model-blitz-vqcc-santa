# SPDX-License-Identifier: Apache-2.0
"""Isolated entry correction and independent analytic unequal-shift replay audit."""
from modshift_compile import *
def batches():
    os.environ['COUNT_LIVE']='0'
    dist=[]
    for A,b,mode in itertools.product((1501,1588),(3,4,7),('affine','perbank')):
        a=alpha(A,b,mode)
        nxt=alpha(A,b,mode,603)
        raw,meta=entry_mask(a,b)
        target=shift(np.zeros((A,5),dtype='u1'),-a.astype(int),b)
        row=save(f'boundaries/A{A}_{mode}_b{b}.kmb',kc.encode_kmb(raw),target*0,target,'strict',
                 seed=12051+A+b,alpha=mode,b=b,components=meta)
        assert row['ccx']==meta['alpha']
        for K,r in itertools.product((32,48,64,74),(16,20,24,30)):
            with np.load(f'matrix/A{A}_K{K}_r{r}/bases.npz') as z:x,y=z['prev'],z['next']
            prev,after=shift(x,a,b),shift(y,nxt,b)
            def same(w):return shift(shift(w,-a.astype(int),b)^x^y,nxt,b)
            assert np.array_equal(same(prev),after)
            failure=same(after)!=prev
            dist.append(dict(A=A,K=K,r=r,mode=mode,b=b,fail_rows=int(failure.any(axis=1).sum()),
                            fail_lanes=int(failure.sum()),fail_onebody=int(failure[:76].sum())))
    assert all(x['fail_rows']>0 and x['fail_onebody']==0 for x in dist)
    dump('unequal.json',dict(unequal_replay=dist,peak_bytes=peak(),peak_commit=peak_commit()))
if __name__=='__main__':batches()
