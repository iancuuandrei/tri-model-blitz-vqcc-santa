# SPDX-License-Identifier: Apache-2.0
"""Zero-carrier word projection. L12 parity is confined to disjoint pairs.
L15 uses only a row's own residues. No parity constraints cross rows for L15.
"""
import numpy as np
from shared_residue import parity
from table import audit
from follow100 import QUADS
def bits(m,lane):
    if m==22:return 2-int(lane>=3)
    return 2+int(lane<20-m)
def signed(q):return (q.astype(int)+64)%128-64
def word(q):return (q%128).astype('u1')
def columns(layout):
    return np.repeat(np.isin(np.arange(15),[k for j in layout for k in (j-1,j)]),5)
def validate(q,layout):
    assert q.dtype==np.uint8 and not parity(q).any() and q.max()<128
    ranks=audit(q)['M16']
    for j,(m,L) in layout.items():
        assert 1<=j<=14 and ranks[j]<=m,(j,ranks,m)
        d=q[:,j*5:j*5+5]^q[:,j*5-5:j*5]
        if L==0:continue
        if m!=12:
            mask=np.array([(1<<bits(m,l))-1 for l in range(5)])
            assert not (d&mask).any()
        if L==12:
            assert j%2==0
            for mask in (9,11,13):
                subset=[i for i in range(16) if i&mask==i]
                rows=np.arange(0,len(q)-mask,16)[:,None]+subset
                assert not np.bitwise_xor.reduce(d[rows],axis=1).any()
        else:assert L==15
    return ranks
def pair_l12(left,right,ha,hb,k):
    # For each possible XOR with k trailing zeroes, jointly optimize the
    # leader and follower against the weighted target over all 64 words.
    n=len(left);size=64>>k
    pad=(-n)%16
    x=np.arange(-32,32)
    a=ha[:,None]*(signed(left)[:,None]-x)**2
    b=hb[:,None]*(signed(right)[:,None]-x)**2
    labels=np.arange(size)
    cost=np.zeros((n+pad,size))
    choice=np.empty((n,size),int)
    for d in labels:
        z=a+b[:,np.arange(64)^(d<<k)]
        choice[:,d]=z.argmin(1)
        cost[:n,d]=z.min(1)
    best=cost.argmin(1)
    rows=(QUADS[None]+np.arange(0,n+pad,16)[:,None,None]).reshape(-1,4)
    mix=labels[:,None]^labels[None,:]
    def half(i):
        z=cost[rows[:,i],None,:]+cost[rows[:,i+1]][:,mix]
        return z.min(2),z.argmin(2)
    p,i=half(0);r,l=half(2)
    j=(p+r).argmin(1)
    a=i[np.arange(len(j)),j]
    b=l[np.arange(len(j)),j]
    best[rows]=np.stack([a,a^j,b,b^j],axis=1)
    t=choice[np.arange(n),best[:n]]
    return word(x[t]),word(x[t^(best[:n]<<k)])
def pure(q,h,followers,m,protected):
    # A consecutive run has one common low residue per lane and address.
    # Enumerate all residues, including the case of an immutable endpoint.
    assert sorted(set(followers))==list(followers)
    out=q.copy()
    for run in np.split(np.array(followers,int),np.where(np.diff(followers)>1)[0]+1):
        if not len(run):continue
        for lane in range(5):
            ix=np.arange(run[0]-1,run[-1]+1)*5+lane
            v=signed(q[:,ix])
            stride=1<<bits(m,lane)
            cost=np.full(len(q),np.inf)
            chosen=v.copy()
            for r in range(stride):
                alt=np.clip(r+stride*np.rint((v-r)/stride).astype(int),-32+r,32-stride+r)
                bad=np.any((alt!=v)&protected[ix],axis=1)
                price=(h[:,ix]*(v-alt)**2).sum(1)
                take=(~bad)&(price<cost)
                chosen[take]=alt[take]
                cost[take]=price[take]
            if not np.all(np.isfinite(cost)):raise ValueError('incompatible frozen endpoints')
            out[:,ix]=word(chosen)
    assert np.array_equal(q[:,protected],out[:,protected])
    return out
def apply(q,h,layout,existing):
    assert not parity(q).any()
    out=q.copy()
    for j,(m,L) in layout.items():
        if j in existing or L==15:continue
        assert j%2==0 and m==16 and j-1 not in layout
        for lane in range(5):
            i=j*5+lane
            out[:,i-5],out[:,i]=pair_l12(q[:,i-5],q[:,i],h[:,i-5],h[:,i],bits(m,lane))
    first={j:v for j,v in layout.items() if v[1]==12}
    new=[j for j in sorted(layout) if j not in existing and layout[j][1]==15]
    if new:
        m=layout[new[0]][0]
        assert all(layout[j][0]==m for j in new)
        out=pure(out,h,new,m,columns({**first,**existing}))
    assert np.array_equal(out[:,columns(existing)],q[:,columns(existing)])
    validate(out,layout)
    return out
if __name__=='__main__':
    rng=np.random.default_rng(135)
    for n in (1588,1714):
        q=word(rng.integers(-32,32,(n,75)))
        h=rng.uniform(size=q.shape)
        fixed={j:(16,12) for j in (10,12,14)}
        r=apply(q,h,fixed,{})
        for m in (20,18,16):
            p={j:(m,15) for j in range(3,15)}
            a=apply(q,h,p,{})
            assert not np.any((a[:,15:]^a[:,10:-5])&3)
            for i in (0,25,n-1):
                assert np.array_equal(a[i:i+1],apply(q[i:i+1],h[i:i+1],p,{}))
            mix={**fixed,**{j:(m,15) for j in (4,5,7,8)}}
            a=apply(r,h,mix,fixed)
            print(n,m,validate(a,mix))


