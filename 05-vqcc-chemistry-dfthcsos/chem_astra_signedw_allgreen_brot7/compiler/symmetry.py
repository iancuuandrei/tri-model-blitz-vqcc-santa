# SPDX-License-Identifier: Apache-2.0
"""Exact orbit operations. All permutations map new indices to old indices."""
from linear import *
from chem import decode,step
from planes import Dataset
import hashlib
def decode_words(z):
    return decode(z['angle_words']*step,z['tree_edges'])
def sign_only(z):
    # A pi shift toggles both daughter signs. Propagate labels of past
    # rotations instead of inferring signs numerically near zeros.
    w=z['angle_words']; labels=[0]*76
    for j,(u,v) in enumerate(z['tree_edges']):
        labels[u]=labels[v]=labels[u]^(1<<j)
    equations=[p^labels[0] for p in labels[1:]]
    for k in (1,5,7,11):
        equations.extend((1<<(5*k+i))^(1<<(5*k+i-5)) for i in range(5))
    allowed=perp(equations,75)
    S=span([g&31 for g in allowed])
    updates=[]
    for j in (3,4):
        # The sign mismatch at the first batch is exactly a low monomial.
        diff=(w[:,j]>>6)^((w[:,j]>>5)&1)
        if not np.any(diff):continue
        p=solve(S,1<<j)
        if p is None:continue
        sel=mul(p,allowed)
        for t in bits(sel):w[:,t]^=diff<<6
        updates.append(dict(slot=j,gauge=list(bits(sel)),changed=int(diff.sum())))
    return updates

def permute(z,seed=0,mode='blocks'):
    rng=Random(seed);w=z['angle_words'];R,B,_=z['W'].shape
    order=np.arange(len(w))
    # Whole 16-row banks preserve the initial low code. Minimize Hamming
    # distance on the Gray path of each set of fully-contained banks.
    s=[(0,76)]+[(76+i*B,76+(i+1)*B) for i in range(R)]
    for start,stop in s:
        if mode=='blocks':
            banks=list(range((start+15)//16,stop//16))
            if len(banks)<2:continue
            gr=sorted(banks,key=lambda i:i^(i>>1));used=[rng.choice(banks)]
            def dist(i,j):
                return sum(int(a^b).bit_count() for a,b in zip(w[i*16:(i+1)*16].flat,w[j*16:(j+1)*16].flat))
            while len(used)<len(banks):
                used.append(min((j for j in banks if j not in used),key=lambda j:(dist(used[-1],j),j)))
            for a,b in zip(gr,used):order[16*a:16*a+16]=np.arange(16*b,16*b+16)
        elif mode=='gray':
            order[start:stop]=sorted(range(start,stop),key=lambda i:(i-start)^((i-start)>>1))
        elif mode=='spectral':
            x=np.unpackbits(w[start:stop].astype(np.uint8),axis=1).astype(float)
            x-=x.mean(0)
            r=np.linalg.eigh(x@x.T)[1][:,-1]
            order[start:stop]=start+np.argsort(r)
    if mode=='groups':
        groups=list(range(R));rng.shuffle(groups)
        order[76:]=np.arange(76,len(w)).reshape(R,B)[groups].ravel()
    assert np.array_equal(np.sort(order),np.arange(len(w)))
    x=order[76:]-76
    groups=(x.reshape(R,B)//B)
    assert np.all(groups==groups[:,0:1])
    z['angle_words']=w[order]
    for k in ('U','W'):
        t=z[k]
        z[k]=t.reshape(-1,t.shape[2])[x].reshape(t.shape)
    z['H2_I']=z['H2_I'][groups[:,0]]
    return order
def symmetry(path,mode='unchanged',seed=0):
    z=dict(np.load(path,allow_pickle=False));u=decode_words(z)
    moves=sign_only(z)
    idx=permute(z,seed,mode)
    diff=np.max(abs(u[idx]-decode_words(z)),axis=1)
    neg=np.max(abs(u[idx]+decode_words(z)),axis=1)
    err=float(np.minimum(diff,neg).max())
    assert err<1e-14
    return z,dict(mode=mode,seed=seed,gauge=moves,max_deviation=err,order=idx.tolist(),
                  moved=int(np.sum(idx!=np.arange(len(idx)))))
def transform(w,ops):
    # All selected candidates from this family preserve the observed domain.
    a=np.arange(2048,dtype=int)
    for i,j in ops:a^=((a>>i)&1)<<j
    assert np.all(a[:A]<A)
    return w[np.argsort(a[:A])]
def rotations(seed,count=8):
    # Elementary transvections preserving the 76 full banks and the
    # three cells at the end. Include shears between high and low.
    rng=Random(seed)
    options=[(i,j)for i in [2,3] for j in range(4) if j!=i]+[(i,j) for i in (4,5,8,9) for j in (0,1,2,3)]+[(i,j)for i in (4,5,6,7,8,9,10)for j in (4,5)if i!=j and not (76>>(i-4)&1)]
    yield []
    for t in range(count):
        yield [rng.choice(options[:6 if t%2==0 else len(options)]) for _ in range(1+t%4)]
def rowstudy(path):
    out=[]
    for mode in ('unchanged','blocks','groups','gray','spectral'):
        z,m=symmetry(path,mode);w=z['angle_words']
        ranks=[Dataset(w,k).b for k in range(15)]
        rec=dict(mode=mode,moved=m['moved'],ranks=ranks,total=sum(ranks),max_vector_delta=m['max_deviation'])
        print(rec,flush=True);out.append(rec)
    Path('rowstudy.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':rowstudy(sys.argv[1])
