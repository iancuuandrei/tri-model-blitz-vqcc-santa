# SPDX-License-Identifier: Apache-2.0
"""Constrained Gray tours that preserve face constraints and the SOS groups."""
import numpy as np
from collections import defaultdict

def tour(z,faces,j):
    # Tour the low bits by the binary-reflected Gray cycle. Treat each tuple
    # of matched rows as indivisible. Swapping tuples is allowed iff each of
    # their addresses belongs to the same rho as the row it replaces.
    n=len(z)
    a=np.arange(len(faces))
    order=a^(a>>1)
    addr=faces[order].copy()
    addr[addr>=n]=n
    group=(addr-76)//60
    group[addr==n]=-2
    group[addr<76]=-1
    # Hamming metric on the concatenated delta vectors.
    padded=np.zeros((n+1,z.shape[1]),np.int32)
    padded[:n]=z
    padded[:,j:]^=padded[:,:-j].copy()
    def asint(row):
        return int.from_bytes(row.astype("<u2").tobytes(),"little")
    packed=[asint(row) for row in padded[addr]]
    def cost(u,v):return (packed[u]^packed[v]).bit_count()
    size=len(order)
    def score(p):return sum(cost(p[i-1],p[i]) for i in range(size))
    pools=defaultdict(list)
    for i,g in enumerate(group):
        pools[tuple(g)].append(i)
    p=list(range(size))
    before=score(p)
    # A globally connected tour with boundary-aware insertion and swaps.
    # This is local search, with no claim of an exact TSP solution.
    for _ in range(5):
        old=score(p)
        for bucket in pools.values():
            for a,i in enumerate(bucket):
                im=(i-1)%size
                ip=(i+1)%size
                best=0
                other=None
                for l in bucket[a+1:]:
                    lm=(l-1)%size
                    lp=(l+1)%size
                    if l in (im,ip):
                        if l==ip:
                            gain=cost(p[im],p[i])+cost(p[l],p[lp])-cost(p[im],p[l])-cost(p[i],p[lp])
                        else: continue
                    else:
                        gain=(cost(p[im],p[i])+cost(p[i],p[ip])+cost(p[lm],p[l])+cost(p[l],p[lp])
                              -cost(p[im],p[l])-cost(p[l],p[ip])-cost(p[lm],p[i])-cost(p[i],p[lp]))
                    if gain>best:best,other=gain,l
                if other is not None:p[i],p[other]=p[other],p[i]
        if old==score(p):break
    idx=np.arange(n+1)
    idx[addr]=addr[p]
    idx=idx[:n]
    assert np.array_equal(np.sort(idx),np.arange(n))
    assert np.array_equal((idx[76:]-76)//60,np.arange(n-76)//60)
    return idx,dict(before=before,after=score(p),moved=int(np.sum(idx!=np.arange(n))),
                    feasible_classes=len(pools),metric="Hamming distance on delta words, Gray cycle")
if __name__=="__main__":
    with np.load("candidate.npz") as s:
        z=s["angle_words"]
    i=np.arange(2048)
    print(tour(z,np.stack((i,i+2048),axis=1),5)[1])
