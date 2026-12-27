# SPDX-License-Identifier: Apache-2.0
from raw import *
def contract(scheme,amp,b):
    # stride is the set of allowable moves after choosing the binary coset.
    # A row's chain can use either parity, whichever is cheaper in that row.
    stride=np.ones(n-1,np.int64);chain=np.full(n-1,-1,np.int64)
    if scheme=='full':pass
    elif scheme.startswith('wf'):
        levels=np.clip(np.rint(float(scheme[2:])+np.log2(amp)),5,b).astype(np.int64)
        stride=1<<(b-levels)
    elif scheme.startswith('tail'):
        stride[int(scheme[4:]):]=2
    elif scheme.startswith('link'):
        start=int(scheme[4:])
        for j in range(start,n-1):
            stride[j]=2;chain[j]=j%6
    elif scheme.startswith('pair'):
        start=int(scheme[4:])
        for j in range(start,n-1):
            stride[j]=2;chain[j]=(j//6)*3+j%3
    elif scheme.startswith('block'):
        span=int(scheme[5:])
        for j in range(n-1):
            stride[j]=2;chain[j]=6*(j//(6*span))+j%6
    else:raise ValueError(scheme)
    return stride,chain
def assign(a,mass,stride,chain):
    origin=np.zeros_like(a,dtype=np.int64)
    for label in np.unique(chain[chain>=0]):
        ids=np.where(chain==label)[0]
        v=a[...,ids]
        cost=1.-2*abs(v/2-np.rint(v/2))*2
        origin[...,ids]=((cost*mass[...,ids]**2).sum(-1,keepdims=True)<0)
    return origin
def valid(q,stride,chain):
    single=chain<0
    assert not np.any(q[...,single]%stride[single])
    for label in np.unique(chain[chain>=0]):
        xs=q[...,chain==label]
        assert not np.any((xs^xs[...,:1])&1)

