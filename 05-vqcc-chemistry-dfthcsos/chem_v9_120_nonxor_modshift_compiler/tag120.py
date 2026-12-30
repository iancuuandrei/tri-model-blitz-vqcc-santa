# SPDX-License-Identifier: Apache-2.0
"""A restricted unequal-shift involution. This is a trajectory experiment only.
One low word bit marks adjacent batches. Its value selects the applicable shift.
"""
from matrix120 import *
def tag_affine(a0,a1,b,minus):
    """Produce T(h,t). The tag t never changes in T, so T^-1 is subtraction."""
    assert len(a0)==len(a1) and b in (3,4,7)
    if b==7:assert not ((a0[:,0]|a1[:,0])&1).any()
    e=Emit()
    V,st=high_basis(e,a0,b)
    W,st1=high_basis(e,a0^a1,b)
    assert not st and not st1
    # Compute only an independent basis of the tagged linear forms.
    S={};stack=[]
    for j in range(5):
        for i in range(b):
            mask=W[j][i]
            if d._solve(S,mask) is None:
                w=e.scratch(1<<11,mask,'tag')
                stack.append((w,1<<11,mask))
                assert d._add(S,mask,1<<w) is None
            V[j][i]^=d._solve(S,mask)
    for j in range(5):
        skip=int(j==0 and b==7)
        adder(e,list(range(18+7*j-b+skip,18+7*j)),V[j][skip:],minus)
    for args in reversed(stack):e.undo(*args)
    assert len(e.free)==82
    return e.ops,e.stats

def mark(ops,delta):
    """Replace one dependent output by a toggling bit with an invertible linear
    transform. Detect loss of information instead of silently dropping a bit."""
    cols=vec(delta)
    other={}
    for i,x in enumerate(cols[1:],1):d._add(other,x,1<<(11+i))
    mask=d._solve(other,cols[0])
    if mask is None:raise ValueError('no dependent bit 0')
    step=linear(mask,11)
    out=delta.copy()
    out[:,0]|=1
    return step+ops+step[::-1]+[('X',11)],out

def compile_tagged(ops,prev,nxt,b,k):
    if not prev.any() and not nxt.any():return ops,{}
    a0,a1=(prev,nxt) if k%2==0 else (nxt,prev)
    sub,sc=tag_affine(a0,a1,b,True)
    add,ac=tag_affine(a0,a1,b,False)
    return join(sub,ops,add),dict(sub=sc,add=ac)

def family():
    os.environ['COUNT_LIVE']='0'
    A=1588;K=32;r=16;b=3
    B=np.zeros((A,5),dtype='u1')
    bases=[]
    alphas=[np.zeros(((A+15)//16,5),dtype='u1')]
    prior={M:(B.copy(),alphas[0]) for M in (5,8,15)}
    words={M:[] for M in prior}
    for k in range(15):
        for trial in range(12):
            try:
                offset=128*k+trial
                ops,x,y,src=core_fixture(A,K,r,offset=offset)
                core,delta=mark(ops,x^y)
                break
            except (ValueError,AssertionError) as err:
                print('new seed',k,trial,repr(err),flush=True)
        else:raise ValueError('no tag')
        raw=kc.encode_kmb(core)
        nq,nb,decoded=kc.decode_kmb(raw)
        symbolic(decoded,nq,nb,np.zeros_like(B),delta,True,False)
        B^=delta
        assert np.all((B[:,0]&1)==((k+1)%2))
        bases.append(B.copy())
        alphas.append(alpha(A,b,'affine',1021+103*k))
        for M in prior:
            # One suffix is shifted. Its entry has a zero unshifted predecessor.
            x,a0=prior[M]
            a1=alphas[-1] if k>=15-M else alphas[0]
            y=shift(B,a1,b)
            assert np.array_equal(y[:76],B[:76])
            out,meta=compile_tagged(core,a0,a1,b,k)
            mode='tagged' if meta else 'strict'
            p=ROOT/f'tag{M}/angle_k_{k}.kmb'
            save(p,kc.encode_kmb(out),x,y,mode,seed=22000+M*100+k,core_offset=offset,
                 k=k,source=src,components=meta,core_ccx=sum(o[0]=='CCX' for o in core))
            words[M].append(y)
            prior[M]=(y,a1)
    assert len(set(map(digest,alphas)))==16
    for M,word in words.items():
        np.savez(ROOT/f'tag{M}/tables.npz',words=np.concatenate(word,axis=1),
            bases=np.concatenate(bases,axis=1),alpha=np.stack([alphas[0]]*(15-M)+alphas[16-M:]))
    print('peak',peak(),peak_commit())
if __name__=='__main__':family()
