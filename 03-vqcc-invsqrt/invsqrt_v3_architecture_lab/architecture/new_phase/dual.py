"""Integral dual certificates for signed residual phase in a parity basis."""
from rank_screen import *
from oracle import config
def intervals(mode):
    z=np.load(ROOT/'cut.npy',mmap_mode='r')
    m=z[262143:1048575]
    m=m[(m['v']>=-256)&(m['v']<=255)]
    q,v,y,e,t=[m[f].astype(np.int64) for f in ('q','v','y','error','tol')]
    assert np.all(m['k']==1)
    s=(y&127)*(1<<29)+e
    if mode=='fitted':
        for j,c in enumerate(config('root')['delta'][8:27],8):
            s-=((y>>(j-1))&1)*c
    ix=((q-128)<<9)+(v&511)
    ub=np.full(1<<16,1<<60,np.int64);lb=-ub.copy()
    np.maximum.at(lb,ix,s-t);np.minimum.at(ub,ix,s+t)
    lo=lb.reshape(128,512);hi=ub.reshape(128,512)
    missing=(hi==1<<60)
    assert np.max(missing.sum(axis=1))==1 and np.all(lo<hi)
    # Only use actual cells, no interpolation at the missing addresses.
    occupied=~missing
    floor=int(np.min((hi-lo)[occupied])//2)
    assert np.abs(hi[occupied]).max() < (1<<39) and np.abs(lo[occupied]).max() < (1<<39)
    return lo,hi,dict(rows=len(m),missing=int(missing.sum()),max_margin=floor)

def generate(mode):
    lo,hi,meta=intervals(mode)
    holes=np.argwhere(hi==(1<<60))
    assert len(holes)==22
    # Subtract the complementary corner. The arbitrary q-only bias and
    # all even weight v parities cancel. Never test a missing pair.
    m=lo-hi[:,::-1]
    m[(hi==1<<60)|(hi[:,::-1]==1<<60)]=0
    V=1-2*((np.arange(512)[:,None]>>np.arange(9))&1)
    H=1-2*(np.vectorize(int.bit_count,otypes=[np.int64])(np.bitwise_and.outer(np.arange(128,dtype=object),np.arange(128,dtype=object)))&1)
    # Choose a reference for branch-and-bound only. All subsequent
    # inequalities and witness sums are integer-exact.
    w=np.rint(m@V/512).astype(np.int64)
    alpha=w.T@H
    idx=np.argsort(-np.abs(alpha),axis=1,kind='stable')
    rank=np.take_along_axis(alpha,idx,axis=1)
    signs=(H[:,idx].transpose(1,2,0)*np.where(rank<0,-1,1)[:,:,None])
    vbit=(((1-signs)//2)<<np.arange(9)[:,None,None]).astype(np.int64)
    # In a partial assignment with b free low signs, the conditional
    # minimum is computed separately over v_low for each fixed q,v_high.
    partial=[]
    for b in range(10):
        mm=m-w[:,:b]@V[:,:b].T
        partial.append(mm.reshape(128,1<<(9-b),1<<b).min(axis=2).T)
    with (ROOT/(mode+'.bin')).open('wb') as out:
        for a in [holes, np.abs(rank),vbit]+partial:
            a.astype('<i8').tofile(out)
    print(mode,meta)
    return meta
if __name__=='__main__':
    meta={k:generate(k) for k in ('dyadic','fitted')}
    (ROOT/'dual_input.json').write_text(json.dumps(meta,indent=2)+'\n')
