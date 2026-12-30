# SPDX-License-Identifier: Apache-2.0
"""Seed the terminal quotient child before unwinding. Join cofactor transport
and S3 on the actual words. The selection, normalization and S3 remain classical."""
from core import *
from cross import front,s3,decode_block,eq
from lifting import convergents,series,rational
from direct import divide_one,special
from seed import pad
def right_child(t,r,cols):
    # For q1,...,qh from T^(2r)/reverse(t), unwind on (F_a,0), a=r-sum deg q.
    # This constructs the padded parent directly, with no final multiplication by F_a.
    x=np.zeros((2*r+1,t.shape[1]),np.int32);x[-1]=1
    def advance(a,b,left):
        v=np.zeros((left,b.shape[1]),np.int32)
        u=np.zeros((left+1,b.shape[1]),np.int32)
        labels=np.full(b.shape[1],-1,np.int32)
        deg=degree(b)
        for j in np.unique(deg):
            ix=deg==j
            mask=slice(None) if ix.all() else ix
            if j<r:
                u[:,mask]=poly(pad(left,cols))
                labels[mask]=left
            else:
                y=b[:int(j)+1,mask]
                q,c=divide_one(a[:,mask],y)
                rem=left+1-len(q)
                assert 0<=rem<left
                child,prev,lbl=advance(y,c,rem)
                val=prod(q,child)
                val[:rem]^=prev
                assert val[-1].all() and len(val)==left+1
                scale=I[val[-1]]
                u[:,mask]=mul(val,scale)
                v[:rem+1,mask]=mul(child,scale)
                labels[mask]=lbl
        assert np.all(u[-1]==1) and np.all(labels>=0)
        return u,v,labels
    d,n,deficit=advance(x,t[::-1],r)
    eq(series(n[::-1],d[::-1],2*r),t)
    return d,n,deficit
def merge(x,cols):
    D=np.full((36,x.shape[1]),-1,np.int32)
    N=np.full((35,x.shape[1]),-1,np.int32)
    labels=np.full(x.shape[1],-1,np.int32)
    deficit=labels.copy()
    for ids,n,d,_,expected in convergents(x[:36],18):
        m=len(n);r=35-m;t=x[:,ids];labels[ids]=m
        if not m:
            # Empty cut fallback: solve the whole word problem once.
            D[:,ids],N[:,ids],deficit[ids]=right_child(t,35,cols)
            continue
        n=n[::-1];d=d[::-1]
        e=front.residual(n,d,t[2*m:],False)
        q=front.flip(d,n)
        eq(q,expected[::-1])
        rhs=front.tail(d,q,e,False)
        u,v,deficit[ids]=right_child(rhs,r,cols)
        for sub,a,b,g,f in front.transport(d,q,u,v):
            assert len(a)==1 and not len(b)
            D[:,ids[sub]]=g;N[:,ids[sub]]=f
    assert (D>=0).all() and (N>=0).all()
    # Read the completed result only. No branch flags or original weight supplied.
    restored,cut,_=front.inverse(D,N)
    eq(restored,x);eq(cut,labels)
    return D,N,deficit,labels
def verify(src,ref,cols):
    hs=[hashlib.sha256() for _ in range(4)]
    stats=collections.Counter();cuts=collections.Counter();hist=collections.Counter()
    U=poly(p.v.U)
    for i in range(0,len(src),2048):
        sl=slice(i,i+2048)
        x=src[sl].T.astype(np.int32)
        d,n,a,m=merge(x,cols)
        cuts.update(map(int,m));hist.update(map(int,a))
        kr,defect,ss=decode_block(d,n)
        stats['jumps']+=pop(defect);stats['max_total_defect']=max(stats['max_total_defect'],int(defect.max()))
        for h,z in zip(hs,(np.vstack((d[:-1],n)),kr,ss)):
            h.update(z.T.astype('<u2').tobytes())
        # Independent CPU reference for the unpadded rational function.
        nz,dz=rational(x,35)
        eq(a,np.argmax(dz[::-1]!=0,axis=0))
        if ref is not None:
            native=ref[sl].T.astype(np.int32)
            l=S[native[:36]];r,_=s3.getdual(l)
            native_k=sq(s3.mod(prod(prod(r,s3.H),S[native[36:]]),s3.mon(l)))
            hs[3].update(native_k.T.astype('<u2').tobytes())
        for a0 in np.unique(a):
            k=int(a0);ix=a==a0
            f=poly(pad(k,cols))
            true_d=dz[::-1][k:,ix]
            eq(prod(true_d,f),d[:,ix])
            if k<35:
                eq(prod(nz[::-1][k:,ix],f),n[:,ix])
                if ref is not None:
                    eq(s3.mod(prod(U,kr[:,ix]),true_d),s3.mod(native_k[:,ix],true_d))
                stats['physical_positions']+=(35-k)*pop(ix)
            else:assert not n[:,ix].any() and not kr[:,ix].any()
            if k:assert not s3.mod(kr[:,ix],f).any()
        stats['rows']+=len(a)
        if i==0:print('VERIFIED seeded cut',dict(stats),flush=True)
    return dict(**stats,cuts=dict(cuts),deficits=[hist[i] for i in range(36)],
        DN_sha=hs[0].hexdigest(),weighted_K_sha=hs[1].hexdigest(),s_sha=hs[2].hexdigest(),
        K76_sha=hs[3].hexdigest() if ref is not None else None,word_errors=0,cut_errors=0,mask_factor_errors=0)
def main():
    src=np.load(ROOT/'tmp'/'S.npy',allow_pickle=False,mmap_mode='r')
    gold=read(ROOT/'receipts'/'seed.json')['VERIFIED']
    assert sha(src)==gold['source_hash']
    cols=gold['columns']
    ref=data()
    fast='--fast' in sys.argv
    if fast:src=np.vstack([src[::101][:1000],src[-14:]])
    directed=np.column_stack([s for _,_,s in special()]+[np.zeros((70,1),np.int32)]).T.astype(np.uint16)
    tests=verify(directed,None,cols)
    full=verify(src,ref,cols)
    assert tests['rows']==631 and tests['deficits']==gold['directed']['deficit_histogram']
    print('VERIFIED direct seed and S3',full,flush=True)
    if fast:return
    assert full['rows']==102414 and full['deficits']==gold['local']['deficit_histogram']
    assert full['K76_sha']==read(ROOT/'astra_s3'/'receipt.json')['VERIFIED']['out_K76']
    assert full['cuts']=={18:102376,17:38} and tests['cuts'][0]==154
    store('seeded',dict(VERIFIED=dict(
        scope='End-to-end word algebra of seeded right-child recursion, top cofactor transport, inverse cut, compact S3. Only the seed injection has a gate price in seed.json.',
        weighted=102400,historical=14,source_hash=sha(src),native_hash=sha(ref),local=full,directed=tests),
        PROJECTED=dict(front_T=None,S3_T=None,peak_Q=None,HMR=None,new_score=None,net_saving=None,build=False)))
if __name__=='__main__':main()
