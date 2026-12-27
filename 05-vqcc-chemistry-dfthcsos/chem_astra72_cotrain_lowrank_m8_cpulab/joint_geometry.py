# SPDX-License-Identifier: Apache-2.0
"""Search orthogonal XOR relations that survive BOTH M=8 and Astra 71 M=10."""
from refine import *
from audit import mixed, rank
sys.path.insert(0,str(HERE/'ref71'))
from tables import addr
def geom():
    a=np.arange(1840)
    hi,lo=addr(1840,9);ix=np.argsort(10*hi+lo)
    x=targets(a,[1,2,4,8,1360])
    mat=((x[:,None]>>np.arange(5))&1).astype('u1')
    assert rank(mat)==5 and not mixed(mat,8).any() and not mixed(mat[ix],10).any()
    av=((a[:,None]>>np.arange(11))&1).astype('u1')
    assert rank(mixed(av[ix],10).reshape(-1,11))==6
    return np.array([1,2,4,8,1360])
def planned(state,count,seed,iters=100):
    q1,q,w,tree,o,g,h,grid,pr,dp=state
    profile=dp[count][1];pkg=[grid[j,k] for j,k in enumerate(profile) if k]
    a=np.arange(76,1840);rng=np.random.default_rng(seed)
    ranks=[v['k'] for v in pkg];n=sum(ranks);split=np.cumsum(ranks)[:-1]
    pool=np.array([np.bitwise_xor.reduce(geom_basis[(i>>np.arange(5))&1==1]) for i in range(1,32)])
    best=np.inf
    for it in range(iters):
        if it<12:mx=rng.choice(pool,n,replace=n>len(pool))
        else:
            mx=m0.copy();j=rng.integers(len(mx));mx[j]=rng.choice(pool)
        masks=np.split(mx,split)
        tags=[targets(a,t) for t in masks]
        bill,take=match(pkg,76,63,len(q),tags)
        if bill<best:best=bill;m0=mx.copy();t0=take.copy()
    plans=[dict(P=p['P'],k=p['k'],idx=p['idx'],masks=m) for p,m in zip(pkg,np.split(m0,split))]
    z,c=encode_words(q,g,h,plans,76,t0)
    assert np.isclose(c.sum(),best)
    wp=w.reshape(len(q),-1)[t0].reshape(w.shape)
    validate(z,plans,76)
    u=decode(z,tree); y=y_of(u,wp)
    H=raw.base-unpack(o.ravel()@y)
    one,ot=assign1(q1,H,tree,plans)
    validate(one,plans)
    e=loss(y)
    s,_=summary(raw,y,wp,o,decode(one,tree))
    print("Both",count,profile,"delta",round(best*4e6*STEP**2,4),"nchange",(z!=q[t0]).sum(),"e2",e,"e1",s['e1_mHa'],flush=True)
    tag='j'+str(count)
    store_screen(tag,z,wp,o,tree,one,dict(plans=plans,profile=profile,order2=t0,order1=ot,raw_e2=e,raw_e1=s['e1_mHa'],delta_sq=best*4e6*STEP**2))
    return tag
if __name__=="__main__":
    geom_basis=geom()
    state=setup(0,pairs(),7)
    for count in (27,29,30):planned(state,count,7400+count)
    del state
    run("j29",67)