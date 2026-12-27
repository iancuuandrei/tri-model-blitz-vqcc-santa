# SPDX-License-Identifier: Apache-2.0
"""CPU lab NumPy V5 projection API. Given angles in radians and diagonal weights,
return canonical target integers and a fixed, differentiable quadratic penalty.
Rows must be ordered in complete groups of 8. The same API works for 76 and 24.
"""
from codes import *
STEP=np.pi/64
def canonical(q,edges):
    q=np.asarray(q,int)
    sign=np.ones((len(q),q.shape[1]+1),np.int8)
    z=np.empty(q.shape,'u1')
    for j in reversed(range(len(edges))):
        a,b=edges[j];x=q[:,j]
        mag=np.minimum(x%64,64-x%64)
        s=np.where(x<64,1,-1)
        c=np.where((x>32)&(x<96),-1,1)
        root=np.where(mag==32,-s*sign[:,b],c*sign[:,a])
        z[:,j]=(mag*root*sign[:,b]*s)%128
        sign[:,a]=root
    assert np.all(z>>6==(z>>5)&1)
    assert np.max(np.abs(decode(z,edges)-sign[:,0,None]*decode(q,edges)))<2e-13
    return z
def build(groups,counts,seed=7272):
    out=[]
    for j,((a,b),k) in enumerate(zip(groups,counts)):
        if not k:continue
        assert b-a in (8,10) and a%5==0
        P=masks(k,seed+101*j+7*k,True,mode=1)[:b-a]
        m=np.random.default_rng(seed+301*j+k).integers(1,8,size=k)
        out.append(dict(idx=list(range(a,b)),P=P,k=k,low=targets(np.arange(8),m)))
    return out
def labels_from_table(price,low,rounds=3):
    # Optimize G_h at fixed L, then L_l at fixed G. Exact conditional minimizers.
    n,L=price.shape; assert n%8==0
    z=price.reshape(n//8,8,L)
    ar=np.arange(L);high=None
    for _ in range(rounds):
        v=sum(z[:,j,ar^b] for j,b in enumerate(low))
        high=v.argmin(1)
        if _==rounds-1:break
        score=np.zeros((8,L))
        for i,b in enumerate(high):score+=z[i][:,ar^b]
        low=score.argmin(1);low^=low[0].copy()
    return (high[:,None]^low[None,:]).ravel().astype('u2'),low
def project(theta,h,plans,kind="sep",fixed=None,exact=True):
    # Signed q in [-32,31], every lane emits a legal 7-bit word.
    t=np.asarray(theta)/STEP
    r=np.rint(t).clip(-32,31)
    q=(r.astype(int)%128).astype('u1')
    z=q.copy();book=[]
    for j,p in enumerate(plans):
        a=p['idx'];P=np.asarray(p['P']);k=p['k']
        hh=h[:,a];g=2*hh*(r[:,a]-t[:,a]);radius=63 if exact else 6
        if fixed is not None:tags=fixed[j]
        elif kind=='affine':
            masks=np.arange(1,k+1)*9
            tags=targets(np.arange(len(t)),masks)
        else:
            assert kind=='sep'
            prices=solve(q[:,a],g,hh,P,k,None,radius,-1)
            tags,low=labels_from_table(prices,p['low'])
        z[:,a],_=solve(q[:,a],g,hh,P,k,tags,radius,-1)
        book.append(tags)
    return z,book
def quadratic(theta,h,z,rho):
    d=theta-STEP*signed(z)
    return float(rho*np.sum(h*d*d)),2*rho*h*d
def verify_book(q,plans,book):
    for p,b in zip(plans,book):
        v=parity(q[:,p['idx']],np.asarray(p['P']))
        assert np.array_equal(v,b)
        m=v.reshape(-1,8)
        assert not np.any(m^m[:,:1]^m[:1,:]^m[0,0])
def test():
    import itertools
    rng=np.random.default_rng(42)
    n=8;theta=rng.uniform(-1.5,1.5,(n,2));h=rng.uniform(.1,2,(n,2))
    p=dict(idx=[0,1],P=masks(3,955,False,2),k=3,low=targets(np.arange(8),[1,2,4]))
    z,b=project(theta,h,[p]);verify_book(z,[p],b)
    choices=np.array(list(itertools.product(range(-32,32),repeat=2)))
    tags=parity((choices%128).astype('u1'),p['P'])
    for j in range(n):
        best=(((theta[j]-STEP*choices[tags==b[0][j]])**2*h[j]).sum(1)).min()
        assert np.isclose(best,quadratic(theta[j],h[j],z[j],1)[0],atol=1e-14)
    return '8/8 exhaustive two-lane 64^2 discrete comparisons'