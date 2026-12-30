# SPDX-License-Identifier: Apache-2.0
"""R4 square_chunk() callback for layout AB. Load independently from R2 chair/check.py.
The caller retains its arithmetic bill. This callback records the selector bill separately.
"""
import runpy
from pathlib import Path

selector = runpy.run_path(str(Path(__file__).with_name('check.py')))
calls = []

def oracle(w,lib,d,pair,lo,r,n,ab,back):
    del lib,lo
    assert (ab and 9<=r<=35) or (not ab and r in (5,7))
    assert len(d)==r and len(pair)==2 and len(w.spare)==876-selector['live'](r)-24
    assert w.pending is None
    dval=w.vals(d)
    current=w.vals(pair)
    if not back:assert not any(sum(current,[]))
    result=selector['op_pair'](current,dval,(1<<n)-1,not ab)
    if back:assert not any(sum(result,[]))
    for word,v in zip(pair,result,strict=True):
        for i,b in zip(word,v,strict=True):
            w.v[i]=b
            if back:w.release(i)
    assert w.vals(d)==dval and w.pending is None
    calls.append(dict(r=r,back=bool(back),**selector['ledger'](r,not ab)))


def small_sp(value,target,back):
    """For the R4 split4.split() / wide4.splitwide() arrays, replacing choice_xor only."""
    n,r=value.shape
    assert r in (5,7) and target.shape==(n,2)
    if not back:assert not target.any()
    np=selector['np']
    pack=selector['pack']
    result=selector['op_pair'](pack(target),pack(value),(1<<n)-1,True)
    target.fill(0)
    for j,w in enumerate(result):
        for i,col in enumerate(w):
            data=np.frombuffer(col.to_bytes((n+7)//8,"little"),dtype=np.uint8)
            target[:,j]^=np.unpackbits(data,bitorder="little")[:n].astype(np.uint16)<<i
    assert pack(target)==result
    if back:assert not target.any()
    calls.append(dict(r=r,back=bool(back),**selector['ledger'](r,True)))

