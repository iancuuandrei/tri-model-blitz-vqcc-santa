# SPDX-License-Identifier: Apache-2.0
"""All rank-one extensions in the 13-check five-row B5 block."""
from joint import *
from collections import Counter
ep=np.load('bench/joint_B5.npz')
X,fan,_=prep(ep['prev'],ep['nxt'])
phi=[pack(r) for r in d._gf2_nullspace(X[1:,G555[0]].reshape(91,100))]
assert len(phi)==13
F=[[dot(a,[(r>>(i*20))&1048575 for i in range(5)]) for r in phi] for a in range(32)]
ker=[[]]+[nullv(f,20) for f in F[1:]]
def sig(a,s):return sum(((v&s).bit_count()&1)<<i for i,v in enumerate(F[a]))
counts=Counter()
for a in range(1,32):
    for b in range(a+1,32):
        if a^b<=b:continue
        for s in set(ker[a]+ker[b]+ker[a^b]):
            u,v=sig(a,s),sig(b,s)
            assert not u or not v or u==v
            counts[u|v]+=1
dist=Counter(counts[0]+counts[r] for r in range(1,8192))
print('max planes',max(dist),flush=True)
res=dict(histogram=dict(sorted(dist.items())),max_planes=max(dist),min_planes_needed=43,extensions=8191)
assert max(dist)<43
g.safe_dump_json('floor5.json',res)
