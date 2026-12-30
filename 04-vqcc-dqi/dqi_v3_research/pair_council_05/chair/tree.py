# SPDX-License-Identifier: Apache-2.0
"""Rank-free algebraic splitting on numeric label bits and exact encoded width at each cut."""
import ctypes as C,time,json,psutil
from fractions import Fraction
from functools import lru_cache
from math import comb,factorial
from anchors import BASE,inputs,directed,sha,sys,np
@lru_cache(None)
def maximum(n,h,padding):
    # Scalar multiplication subexpressions for interpolation at branching nodes, without routing.
    if not h:
        assert n<=1 or padding
        return 0
    half=1<<(h-1)
    lo=0 if padding else max(0,n-half)
    return max((n-1 if j and j<n else 0)+maximum(n-j,h-1,padding)+maximum(j,h-1,False)
        for j in range(lo,min(n,half)+1))
def budget():
    ceiling=sum(Fraction(comb(34,i-1),factorial(i)) for i in range(1,36))
    assert 1024<ceiling<2048
    costs=[]
    for h in range(1,13):
        k=sum(Fraction(comb(1<<h,b)*comb(34,b-1),1<<(h*b)) for b in range(1,min(35,1<<h)+1))
        assert k<=ceiling
        bits=0
        while (1<<bits)<k:bits+=1
        costs.append(dict(depth=h,kraft_without_overhead=float(k),minimum_constant_for_this_code=bits))
    assert max(row['minimum_constant_for_this_code'] for row in costs)==11
    general=maximum(35,12,True);distinct=maximum(35,12,False)
    assert (general,distinct)==(342,327)
    return dict(bound=float(ceiling),exact_bound=str(ceiling),per_depth=costs,
        max_sum_parent_degrees_minus_one_at_branching_nodes=general,
        same_without_padding=distinct,interpolation_products_conditional_only=3*general)
def main():
    fast="--fast" in sys.argv
    limit=budget()
    x=directed() if fast else inputs()
    w=C.CDLL(str(BASE/'tmp'/'tree.dll'))
    I=C.c_int;P=C.c_void_p
    w.startS.argtypes=w.startD.argtypes=[I,P,P]
    w.tree_trial.argtypes=[I]+[P]*5
    rows=[]
    samples=[("directed",x)] if fast else [("weighted",x[:102400]),("directed",x[102400:])]
    start=time.monotonic()
    for name,p in samples:
        n=len(p);s=np.empty_like(p);d=np.empty((n,35),np.uint16)
        assert not w.startS(n,p.ctypes.data,s.ctypes.data)
        assert not w.startD(n,s.ctypes.data,d.ctypes.data)
        stats=np.zeros((12,36),np.int64)
        packed=np.empty((n,107),np.uint8)
        for i in range(0,n,12800):
            rc=w.tree_trial(min(n-i,12800),s[i:].ctypes.data,d[i:].ctypes.data,p[i:].ctypes.data,stats.ctypes.data,packed[i:].ctypes.data)
            assert rc==0,(name,i,rc)
            print("VERIFIED tree",name,min(n,i+12800),round(time.monotonic()-start,1),flush=True)
        assert np.all((packed[:,-1]&248)==0)
        assert np.all(stats.sum(axis=1)==n)
        for h in range(1,13):
            bins=p[:,:35]>>(12-h)
            sizes=1+np.count_nonzero(bins[:,1:]!=bins[:,:-1],axis=1)
            assert np.array_equal(np.bincount(sizes,minlength=36),stats[h-1])
        rows.append(dict(group=name,n=n,pair_sha256=sha(p),four_bit_boundary_sha256=sha(packed),nonempty_by_level=stats.tolist()))
    if fast:return
    assert sha(x[:102440])==json.loads((BASE/'receipts'/'compatible_chain.json').read_text())['VERIFIED']['pair_sha256']
    info=dict(scope="Classical N1,D splitting and canonical serialization only. Payload width at layer boundaries, not a quantum workspace or time assertion.",
        samples=rows,weighted=102400,directed=len(x)-102400,errors=0,all_splits_from_D_and_N_only=True,
        leaf_pair_mismatches=0,reverse_parent_mismatches=0,fixed_packet_bits=851,
        count_code=limit,peak_RSS_bytes=psutil.Process().memory_info().peak_wset)
    (BASE/'receipts'/'tree.json').write_text(json.dumps(dict(VERIFIED=info,PROJECTED=dict(circuit_Q=None,T=None,build=False)),indent=2)+'\n',encoding='utf-8')
if __name__=="__main__":main()
