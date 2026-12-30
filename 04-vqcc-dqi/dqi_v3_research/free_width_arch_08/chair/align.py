# SPDX-License-Identifier: Apache-2.0
"""Right-align the current row on the inactive branch.
No gates are claimed for this reversible format change. The two pivot
gates themselves see only this payload, one supplied flag, and clean wires.
"""
from local8 import *
def store_row(z,level,enabled,k,perm,active):
    w=np.empty_like(z)
    w[:,perm]=z
    ix=np.flatnonzero(enabled)
    if active!=perm:w[np.ix_(ix,active)]=z[ix]
    assert np.all(level[~enabled]<=k)
    for m in range(k):
        ids=np.flatnonzero((~enabled)&(level==m))
        if not len(ids):continue
        n=2*k+1;h=k-m
        a,b,e=ag.decode(z[ids,:n].T,m)
        assert not e[:h].any() and a[0].all()
        f=np.vstack((e[:h],a));g=np.vstack((e[h:],b))
        t=blank(n,len(ids))
        t[0]=f[0];t[1::2]=f[1:];t[2::2]=g
        w[np.ix_(ids,perm[:n])]=t.T
    return w
def read_row(w,enabled,k,perm,active,degree):
    # From the flag and real occupied outputs only. No level is supplied.
    z=w[:,perm].copy()
    ids=np.flatnonzero(enabled)
    if active!=perm:z[ids]=w[np.ix_(ids,active)]
    level=np.full(len(z),degree,np.int32)
    off=np.flatnonzero(~enabled)
    level[off]=k
    cand=off[z[off,0]==0]
    if len(cand):
        n=2*k+1
        tail=z[cand,1:n:2].T
        h=1+first(tail)
        assert (h<=k).all()
        level[cand]=k-h
        for g,sl in groups(h):
            ix=cand[sl];m=k-g
            a,b,_=ag.decode(z[ix,:n].T,k)
            assert not a[:g].any() and a[g].all()
            z[ix,:n]=ag.encode(a[g:],b[g:],np.vstack((a[:g],b[:g]))).T
    return z,level
