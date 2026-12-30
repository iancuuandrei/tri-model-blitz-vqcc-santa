# SPDX-License-Identifier: Apache-2.0
"""All codimension-one extensions of the mixed row space of the 83-rank Q block."""
from exact169 import *
from collections import Counter
def shadow(X):
    M=X[1:,Q66,:].reshape(91,96)
    phi=[pack(r) for r in d._gf2_nullspace(M)]
    assert len(phi)==13
    F=[[dot(a,[(r>>(i*16))&65535 for i in range(6)]) for r in phi] for a in range(64)]
    fiber=[nullv(F[a],16) for a in range(64) if a] 
    fiber.insert(0,[])
    def image(a,s):
        return sum(((f&s).bit_count()&1)<<i for i,f in enumerate(F[a]))
    counts=Counter()
    for a in range(1,64):
        for b in range(a+1,64):
            if a^b<=b:continue
            for s in set(fiber[a]+fiber[b]+fiber[a^b]):
                u,v=image(a,s),image(b,s)
                assert u==0 or v==0 or u==v
                counts[u|v]+=1
    dist=Counter(counts[0]+counts[r] for r in range(1,8192))
    assert max(dist)<41
    return dict(rank=83,extensions=8191,max_planes=max(dist),histogram=dict(sorted(dist.items())),min_writes=43)
if __name__=='__main__':
    out={}
    for k in [10,12,14]:
        nm=f'original_B{k}' if k!=14 else 'matched_B14'
        ep=np.load('bench/'+nm+'.npz')
        X,fan,emit=prep(ep['prev'],ep['nxt'])
        p=admissible(catalog(X[1:,P66].reshape(91,96)))
        q=shadow(X)
        cost=79+8+43+(43 if k==14 else 44)
        assert k==14 or p['possible']==False
        out[nm]=dict(P=p,Q=q,restricted_floor=cost)
        print(nm,out[nm],flush=True)
    g.safe_dump_json('floor66.json',out)
