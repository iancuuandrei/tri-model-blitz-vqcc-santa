# SPDX-License-Identifier: Apache-2.0
"""Rank screens are necessary conditions for separability, not CCX estimates."""
from symmetry import *
from math import comb,prod
from itertools import combinations
from ctypes import c_void_p
def gaussian(n,r):
    return prod((1<<n)-(1<<i) for i in range(r))//prod((1<<r)-(1<<i) for i in range(r))
def domain(axes):
    a=np.arange(A,dtype=np.uint16)
    return sum(((a>>j)&1)<<i for i,j in enumerate(axes))
def screen(w,L,name,random_count):
    ar=np.arange(A,dtype=np.uint16);rng=Random(5199+L)
    idx=list(combinations(range(11),L))
    C=[domain([*p,*[i for i in range(11) if i not in p]]) for p in idx]
    axis=len(C);moves=[]
    for it in range(random_count):
        a=ar.copy();ops=[]
        for _ in range(30):
            i,j=rng.sample(range(11),2);ops.append((i,j))
            a^=((a>>i)&1)<<j
        C.append(a);moves.append(ops)
    maps=np.ascontiguousarray(C,dtype=np.uint16)
    assert np.all(np.diff(np.sort(maps,axis=1).astype(int),axis=1)>0)
    T=np.zeros((15,A),np.uint64)
    for k in range(15):
        d=w[:,5*k:5*k+5]^(w[:,5*k-5:5*k] if k else 0)
        T[k]=(d.astype(np.uint64)@(1<<np.arange(0,35,7,dtype=np.uint64)))
    ranks=np.zeros((len(maps),15),dtype=np.uint8)
    fn=CDLL(str(Path('masked.dll').resolve())).ranks
    fn.argtypes=[c_int,c_void_p,c_int,c_void_p,c_void_p]
    assert fn(len(maps),maps.ctypes.data,L,T.ctypes.data,ranks.ctypes.data)==int(ranks.sum())
    out=dict(axes=axis,random=random_count,subspaces=gaussian(11,L),low=L,
        first=ranks[0].tolist(),best_axis=ranks[:axis].min(0).tolist(),
        best_random=ranks[axis:].min(0).tolist(),best_axis_indices=[idx[j] for j in ranks[:axis].argmin(0)],
        best_random_ids=ranks[axis:].argmin(0).tolist(),
        range_hist=[np.bincount(r,minlength=36).tolist() for r in ranks.T])
    print(L,axis,out['subspaces'],out['first'],out['best_axis'],out['best_random'],flush=True)
    return out
if __name__=='__main__':
    z=np.load(sys.argv[1])
    out=[screen(z['angle_words'],n,sys.argv[1],int(sys.argv[2])) for n in (3,4,5)]
    Path('scan.json').write_text(json.dumps(out,indent=2))
