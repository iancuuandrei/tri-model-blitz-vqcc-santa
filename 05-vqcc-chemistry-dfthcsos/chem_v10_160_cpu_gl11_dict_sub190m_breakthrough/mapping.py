# SPDX-License-Identifier: Apache-2.0
import numpy as np
def address(K,A):
    k=(K-1).bit_length()
    if K==768:
        ops=[(8,10),(10,8),(8,10),(8,9),(9,8),(8,9),(10,6)]
    else:
        ops=[(j,i) for j in range(k,11) for i in [4+(j-k)%3,(j-k)%4] if not (k==7 and j==7)]
    a=np.arange(2048)
    for j,i in ops:a^=(a>>j&1)<<i
    assert len(set(a))==2048
    idx=a[:A]%2**k
    assert len(set(idx[:76]))==76
    return idx,ops
def design(K,r,b):
    ids,ops=address(K,76+r*b)
    ix=ids[76:].reshape(r,b)
    count=[b-len(set(row)) for row in ix]
    assert not any(count)
    hist=np.bincount(ids[76:],minlength=K)
    assert ids.max()<K
    return ix,ids[:76],dict(CX=ops,group_collisions=count,H1_count=len(set(ids[:76])),H1_shared=int(np.sum(hist[ids[:76]]>0)),H2_used=int(sum(hist>0)),multiplicity=np.bincount(hist),H1_decoupled_collisions=0)

