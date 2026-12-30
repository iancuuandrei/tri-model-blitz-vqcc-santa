# SPDX-License-Identifier: Apache-2.0
"""Exact prefix interpolation and cache-rank completion over GF(2)."""
from features127 import *
from math import comb
from itertools import combinations
def witness(rows,x):
    space={}
    for i,val in enumerate(rows):
        code=1<<i
        while val:
            p=val.bit_length()
            if p not in space:space[p]=(val,code);break
            z,w=space[p];val^=z;code^=w
    code=0
    while x:
        p=x.bit_length()
        if p not in space:return len(space),None
        z,w=space[p];x^=z;code^=w
    return len(space),code
def rowints(x):return [int.from_bytes(y.tobytes(),'little') for y in x]
def bank(anf,m,mixed):
    # ANF columns h with weight 0 or 1 are a free affine basis. Only the last h can be partial.
    a=len(anf);p=a//m;rem=a%m
    mat=np.zeros((2048//m,m,5),dtype='u1')
    mat.reshape(-1,5)[:a]=anf
    cols=mat[:,int(mixed):,:]
    rows=rowints(cols)
    index=[h for h in range(p) if h.bit_count()>1]
    core=[rows[h] for h in index]
    n=rank(core);ext=0;code=None
    if rem and p.bit_count()>1:
        mask=(1<<(40*(rem-int(mixed))))-1
        _,code=witness([y&mask for y in core],rows[p]&mask)
        if code is None:ext=1
        else:
            completion=lin(core,code)
            assert completion&mask==rows[p]
            rows[p]=completion
            cols[p]=np.frombuffer(completion.to_bytes(cols[p].nbytes,'little'),dtype='u1').reshape(-1,5)
    assert rank([rows[h] for h in range(len(rows)) if h.bit_count()>1])==n+ext
    # Explicitly invert the selected coefficients and verify every legal address.
    completed=mobius(mat.reshape(2048,5))
    assert np.array_equal(completed[:a],mobius(anf))
    return dict(min_H=n+ext,full_banks_rank=n,partial_increment=ext,witness=None if code is None else hex(code),completion_hash=digest(completed.tobytes()),zero_tail_ANF=rank([x for i,x in enumerate(rowints(np.pad(anf,((0,2048-a),(0,0))).reshape(-1,m,5)[:,int(mixed):])) if i.bit_count()>1]))
def assess(a,w,suffix=''):
    deg=np.array([i.bit_count() for i in range(2048)])
    hist=np.bincount(deg[:a],minlength=12)
    z=mobius(w);assert np.array_equal(mobius(z),w)
    # Solve all missing coefficients at once. The unknown block is a unit triangular zeta matrix.
    padded=np.pad(z,((0,2048-a),(0,0)))
    extension=mobius(padded)
    assert np.array_equal(extension[:a],w) and np.array_equal(mobius(extension),padded)
    np.save(f'exact/{a}{suffix}_extension.npy',extension)
    zz=mobius(np.pad(w,((0,2048-a),(0,0))))
    exact_plane=[];degree_plane=[];flat_lb=[]
    for j in range(5,-1,-1):
        col=z>>j&1
        high=col[deg[:a]>3]
        exact_plane.append(int((high.sum(0)==0).sum()))
        degree_plane.append(np.max(deg[:a,None]*col,axis=0).tolist())
        # Any 4-flat in the prefix has zero XOR in RM(3). A partition yields an additive lower bound.
        strongest=np.zeros(w.shape[1],dtype=int)
        for group in combinations(range(11),4):
            mask=sum(1<<g for g in group)
            anchors=np.arange(a)
            anchors=anchors[((anchors&mask)==0)&((anchors|mask)<a)]
            delta=np.zeros((len(anchors),w.shape[1]),'u1')
            for n in range(16):
                ix=sum(1<<group[t] for t in each(n))
                delta^=w[anchors|ix]
            strongest=np.maximum(strongest,((delta>>j)&1).sum(axis=0).astype(int))
        flat_lb.append(int(strongest.sum()))
    info=[]
    for k in range(15):
        f=w[:,5*k:5*k+5].copy()
        if k:f^=w[:,5*k-5:5*k]
        f0=mobius(f)
        rec=dict(k=k,min_degree=int(max(deg[:a][f0.any(1)])))
        for m in [16,8]:
            sel=(np.arange(a)%m!=0)&(np.arange(a)>=m)
            rec[str(m)]=dict(all=bank(f0,m,False),mixed=bank(f0,m,True),mixed_output_rank=rank(rowints(f0[sel])))
            zp=mobius(np.pad(f,((0,2048-a),(0,0)))).reshape(-1,m,5)
            rec[str(m)]['zero_value_H']=rank([x for i,x in enumerate(rowints(zp)) if i.bit_count()>1])
        info.append(rec)
    return dict(A=a,values_free=2048-a,source=str(paths[a]),source_sha=sha(paths[a]),words_sha=digest(w.tobytes()),degree_histogram=hist.tolist(),RM3_dim=int(hist[:4].sum()),RM3_exact_by_bit=exact_plane,min_degree_by_bit=degree_plane,flat_lower_bounds=flat_lb,extension_sha=digest(extension.tobytes()),extension_min_degree=int(max(deg[padded.any(1)])),zero_padding_degree=int(max(deg[zz.any(1)])),nonzero_masks_by_degree=[int(padded[deg==j].any(1).sum()) for j in range(12)],zero_padding_masks_by_degree=[int(zz[deg==j].any(1).sum()) for j in range(12)],batches=info,peak=peak())
if __name__=='__main__':
    Path('exact').mkdir(exist_ok=True)
    for a in [1588,1501,1219,1473]:
        v=assess(a,load(a)['angle_words'].astype('u1'))
        print(a,v['RM3_dim'],v['RM3_exact_by_bit'],v['extension_min_degree'],v['peak'],flush=True)
        save(f'exact/{a}.json',v)
    aux=D/'exports/15_95_29_compressed.npz'
    with np.load(aux) as ar:
        v=assess(1501,ar['angle_words'].astype('u1'),'_compressed')
        v.update(source=str(aux),source_sha=sha(aux))
        save('exact/1501_compressed.json',v)
