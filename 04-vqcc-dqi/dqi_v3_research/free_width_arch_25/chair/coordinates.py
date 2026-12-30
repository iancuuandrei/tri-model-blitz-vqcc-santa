# SPDX-License-Identifier: Apache-2.0
"""A complete, invertible classical change of the 4095 twelve-bit masks.
Compute all 840 columns of the pivot map and count in-place bit additions.
No quantum data enters the classical map.
"""
from opposite import *
from collections import Counter

def xor_schedule(rows):
    # Reduce the map to identity and apply the same transformations to
    # every binary basis column packed into an independent Python int.
    a=rows.copy();n=len(a);count=0
    for i in range(n):
        if not (a[i]>>i)&1:
            j=next(j for j in range(i+1,n) if (a[j]>>i)&1)
            a[i]^=a[j];count+=1
        for j in range(n):
            if j!=i and a[j]>>i&1:a[j]^=a[i];count+=1
    assert a==[1<<i for i in range(n)]
    return count

def compute():
    mod,scan,_,_,_,_,checks=geometry(19)
    x=I[np.array([*mod.FULL[1:71],*scan],dtype=np.int32)].astype(np.int32)
    assert sorted(x)==list(range(1,4096))
    v=np.empty((4095,70),np.int32)
    v[:,0]=x
    for j in range(1,70):v[:,j]=mul(v[:,j-1],x)
    vi=basis24.gauss(v[:70])
    # Lambda(z)=z_0. The coefficient representing a binary mask exists
    # uniquely because this multiplication pairing is nondegenerate.
    dual=np.zeros(4096,np.int32);values=np.arange(4096,dtype=np.int32)
    for k in range(12):dual|=(mul(1<<k,values)&1)<<k
    assert len(np.unique(dual))==4096
    inv=np.argsort(dual).astype(np.int32)
    unit=1<<np.arange(12,dtype=np.int32)
    inputs=np.zeros((70,840),np.int32)
    for j in range(70):inputs[j,12*j:12*j+12]=unit
    changed=dual[basis24.linear(vi,inv[inputs])]
    eq(dual[basis24.linear(v[:70],inv[changed])],inputs)
    matrix=[int.from_bytes(np.packbits((a>>j)&1,bitorder='little').tobytes(),'little') for a in changed for j in range(12)]
    cnt=xor_schedule(matrix)
    # The lower-left rectangular block operates on distinct mask words.
    # Each nonzero bit of its binary matrix is a single classical XOR.
    images=dual[mul(values[:,None],inv[unit][None,:])]
    pc=np.array([i.bit_count() for i in range(4096)],dtype=np.int32)
    cost=pc[images].sum(axis=1)
    rectangle=int(cost[v[70:]].sum())
    rng=np.random.default_rng(180612)
    masks=rng.integers(0,4096,(4095,64),dtype=np.int32)
    opened=masks.copy()
    opened[:70]=dual[basis24.linear(vi,inv[masks[:70]])]
    shift=dual[basis24.linear(v,inv[opened[:70]])]
    eq(shift[:70],masks[:70])
    opened[70:]^=shift[70:]
    closed=opened.copy()
    closed[70:]^=dual[basis24.linear(v[70:],inv[closed[:70]])]
    closed[:70]=dual[basis24.linear(v[:70],inv[closed[:70]])]
    eq(closed,masks)
    # Independent arbitrary error vectors, not restricted to sparse roots.
    er=rng.integers(0,4096,masks.shape,dtype=np.int32)
    moments=basis24.linear(v.T,er)
    def phase(a,b):return np.bitwise_xor.reduce(pc[a&b]&1,axis=0)
    eq(phase(masks,er),phase(opened[:70],moments)^phase(opened[70:],er[70:]))
    return dict(binary_dimension=49140,pivot_dimension=840,explicit_pivot_basis=840,
        field_plane_pairings=4096,full_dense_trials=64,failed=0,
        input_sha=hashlib.sha256(masks.astype('<u2').tobytes()).hexdigest(),
        coordinates_sha=hashlib.sha256(opened.astype('<u2').tobytes()).hexdigest(),
        classical_xors_each_way=cnt+rectangle,pivot_xors=cnt,residual_xors=rectangle,
        extra_logical_classical_wires=0,closures=len(checks),
        scope='In-place binary linear map, before translation to a contest instruction stream.')
if __name__=='__main__':
    r=compute();print('VERIFIED',r,flush=True)
    finish('coordinates',r,missing=['cost and wiring of emitted classical controls','full on-wire contest integration'])
