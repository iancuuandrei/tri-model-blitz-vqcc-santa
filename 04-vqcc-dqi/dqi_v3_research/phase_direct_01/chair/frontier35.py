# SPDX-License-Identifier: Apache-2.0
"""A cut invariant with respect to EVERY public moment correction.
No independent-data claim for two powers of the same locator."""
from open35 import *
def rank(M,witness=False):
    a=M.copy()
    rows,cols=a.shape
    p=0;inds=[]
    for i in range(cols):
        if p==rows:break
        where=np.flatnonzero(a[p:,i])
        if not len(where):continue
        pos=p+int(where[0])
        a[[p,pos]]=a[[pos,p]]
        v=mul(a[p,i:],iv[a[p,i]])
        a[p+1:,i:]^=mul(a[p+1:,i:i+1],v[None,:])
        a[p,i:]=v
        p+=1
        inds.append(i)
    if witness:
        assert len(inds)==p and not np.tril(a[:p,inds],-1).any()
        return p,inds
    return p
def squarefree():
    table=P.build_76_tables()
    u=np.array(table['U'],F.Z)
    kap=table['kap']
    j=[0,1]
    for v in kap:j=P.poly_mul_scalar(j,[int(v),1,1])
    j=np.array(j,dtype=F.Z)
    # J^2/U=m_first. All powers with h>=2 are polynomial multiples.
    assert len(j)==36
    r,q=rem(prod(j[:,None],j[:,None]),u[:,None])
    assert not r.any() and list(map(int,q[:,0]))==[kap[0],1,1]
    return u,j
def right(mask,t,j):
    h=1<<t
    assert 2<=h<=32
    # All row/column addresses below 4095. No wrap or implicit padding.
    rows=35*h;cols=4095//h-34
    ix=np.arange(rows)[:,None]+h*np.arange(cols)
    assert ix.max()<4095 and cols>36
    data=mask[ix]
    # Convolve on the column variable with J to the h-th power.
    # The correction p of degree at most 69 contributes only through
    # degree 69+35*h-68=35*h+1. Discard columns 0..35.
    new=zeros(rows,cols-36)
    for i,a in enumerate(frob(j,t)):
        if a:new^=mul(data[:,36-i:cols-i],a)
    return new
def profile(mask,r):
    u,j=squarefree()
    r0=np.pad(r,(0,len(mask)-len(r)))
    assert np.array_equal(frob(j,1),prod(u[:,None],np.array([P.build_76_tables()['kap'][0],1,1],dtype=F.Z)[:,None])[::2,0])
    cuts=[];proof=[]
    for t in range(13):
        h=1<<t
        m=active(r,h)
        order=rank(m if len(m)<=m.shape[1] else m.T)
        assert order==min(m.shape)
        v=dict(t=t,stride=h,shape=list(m.shape),rank=order,one_pass_symbol_bits=12*order)
        if 1<=t<=5:
            a=right(mask,t,j);b=right(r0,t,j)
            eq(a,b)
            rank0,cols=rank(a,True)
            assert rank0==min(a.shape)
            # If A is tall, use its independent rows to give a square minor.
            rank1,rows=rank(a.T,True)
            assert rank0==rank1 and rank0==rank(a[np.ix_(rows,cols)])
            v['for_every_moment_correction_at_least']=rank0
            proof.append(dict(t=t,shape=list(a.shape),rank=rank0,sha=sha(a),rows=rows,cols=cols))
        cuts.append(v)
        print('VERIFIED',v,flush=True)
    assert cuts[3]['rank']==cuts[3]['for_every_moment_correction_at_least']==280
    assert cuts[3]['one_pass_symbol_bits']==3360
    return dict(cuts=cuts,annihilator=j.tolist(),certificates=proof,mask_sha=sha(mask),corrected_sha=sha(r))
def compressed(mask,t,dd,nn):
    # Recorded peak rank is a property of the public matrix. When the
    # operands do share D, one can always collapse down to 35 field weights
    # by preconditioning the output on D. Test the actual column formula.
    h=1<<t
    d=dd[::-1]
    m=active(mask,h)
    B=frob(jet(np.ones_like(nn[:1]),d,m.shape[1],12-t),t)
    a=linear(m,B)
    u=jet(np.ones_like(nn[:1]),d,len(mask),t)
    cols=[]
    for r in range(35):
        n=min(len(a)-r,len(u))
        cols.append(np.bitwise_xor.reduce(mul(a[r:r+n],u[:n]),axis=0))
    coeff=mul(np.vstack(cols),iv[d[0]])
    v=np.bitwise_xor.reduce(mul(nn[::-1],coeff),axis=0)
    return v,coeff
def prove_shared(r,fast):
    # D,N only for the public formula. Check every one of the 35 independent
    # N columns without assuming they are reached in the end-to-end run.
    rng=np.random.default_rng(76350816)
    M=np.load(old(6)/'tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    n=2 if fast else 35
    x=M[rng.choice(102400,n,replace=False),:70]
    reasons,d,v,_,_=P.run_76_batch(x.T.astype(np.int32));assert not any(reasons)
    d=d.astype(F.Z);v=v.astype(F.Z)
    w=divide(np.ones_like(v[:1]),d[::-1],len(r))
    c=np.vstack([np.bitwise_xor.reduce(mul(r[i:,None],w[:len(r)-i]),axis=0) for i in range(35)])
    want=np.bitwise_xor.reduce(mul(c,v[::-1]),axis=0)
    for t in (2,3,4,5,7,10):
        z,k=compressed(r,t,d,v)
        eq(z,want);eq(k,c)
    return dict(points=n,independent_columns=35*n,cuts=6,coefficient_sha=sha(c),dot_sha=sha(want))
if __name__=='__main__':
    mask=masks()[0];p,r=opened(mask)
    data=profile(mask,r)
    data['with_shared_locator']=prove_shared(r,'--fast' in sys.argv)
    result('frontier',data,dict(scope='A fixed mask and every public correction at stride 8. The rank binds one-pass independent summary schemes. 35 weights suffice algebraically with the shared D. No physical cost assigned.'))
