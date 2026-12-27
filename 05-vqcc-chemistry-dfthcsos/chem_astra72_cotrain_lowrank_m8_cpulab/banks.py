# SPDX-License-Identifier: Apache-2.0
"""Additional bank-separable syndrome projections. Alternating exact finite label assignment and row matching."""
from refine import *
from v5 import labels_from_table
def adapt(state,count,free,seed,iters=7):
    q1,q,w,tree,o,g,h,grid,pr,dp=state
    profile=dp[count][1]
    pkg=[grid[j,k] for j,k in enumerate(profile) if k]
    # Joint in both blocks, never cross N=76 and never move projectors across rho.
    H=raw.base-unpack(o.ravel()@y_of(decode(q,tree),w))
    g1,h1=prices1(q1,H,tree);GG=np.vstack((g1,g));HH=np.vstack((h1,h));allq=np.vstack((q1,q))
    P=[];rng=np.random.default_rng(seed)
    bill,take,mask=search_assignment(pkg,76,63,len(q),seed,tries=7)
    for i,p in enumerate(pkg):
        a=p['idx'];v1=solve(q1[:,a],g1[:,a],h1[:,a],p['P'],p['k'])
        P.append(dict(idx=a,P=p['P'],k=p['k'],cost=np.vstack((v1*.43,p['cost'])),masks=mask[i]))
    A=np.arange(len(allq))
    base=[targets(A,m) for m in mask]
    labels=[t.copy() for t in base]
    blocks=np.r_[np.arange(76),76+take]
    progress=[]
    if free>0:
        lookup=[targets(np.arange(1<<free),rng.integers(1,1<<free,size=p['k'])) for p in P]
    for it in range(iters):
        if free<0:
            for j,p in enumerate(P):
                cost=p['cost'][blocks]
                init=labels[j][:8]^labels[j][0]
                labels[j],_=labels_from_table(cost,init,2)
        elif free>0:
            price=np.zeros((230,1<<free))
            for j,p in enumerate(P):
                v=base[j]
                for b in range(8):
                    price+=p['cost'][blocks[b::8,None],v[b::8,None]^lookup[j][None,:]]
            loc=price.argmin(1)
            for j,p in enumerate(P):
                labels[j]=base[j]^np.repeat(lookup[j][loc],8)
        x1=[dict(cost=p['cost'][:76]) for p in P];x2=[dict(cost=p['cost'][76:]) for p in P]
        b1,t1=match(x1,0,76,76,[v[:76] for v in labels])
        b2,t2=match(x2,76,63,len(q),[v[76:] for v in labels])
        blocks=np.r_[t1,t2+76]
        progress.append([b1*4e6*STEP**2,b2*4e6*STEP**2])
    plans=[]
    new=allq[blocks].copy()
    for p,v in zip(P,labels):
        a=p['idx']
        mat=v.reshape(230,8)
        assert not np.any(mat^mat[:,:1]^mat[:1]^mat[0,0])
        new[:,a],_=solve(new[:,a],GG[blocks[:,None],a],HH[blocks[:,None],a],p['P'],p['k'],v)
        plans.append(dict(idx=a,P=p['P'],k=p['k'],labels=v))
    check(new,plans,0)
    assert np.array_equal(t2//63,np.arange(len(q))//63)
    ww=w.reshape(len(q),-1)[t2].reshape(w.shape)
    d=energy(decode(new[76:],tree),ww,o,new[:76],tree)
    ident=f'b{count}_{free}'
    print(ident,profile,progress[0],progress[-1],d,flush=True)
    meta=dict(plans=plans,profile=profile,src=0,order1=t1,order2=t2,progress=progress,free=free,initial=d)
    store_screen(ident,new[76:],ww,o,tree,new[:76],meta)
    return ident
def rank_probe():
    st=from_screen('perm426')
    z,w,o,t,one,meta=st
    H=raw.base-unpack(o.ravel()@y_of(decode(z,t),w))
    g,h,_=prices(z,w,t,True);g1,h1=prices1(one,H,t)
    g=np.vstack((g1,g));h=np.vstack((h1,h));q=np.vstack((one,z))
    a=list(range(20,30));P=masks(1,1729)
    price=solve(q[:,a],g[:,a],h[:,a],P,1)
    labels,_=labels_from_table(price,targets(np.arange(8),[1]))
    q[:,a],_=solve(q[:,a],g[:,a],h[:,a],P,1,labels)
    meta["plans"].append(dict(idx=a,P=P,k=1,labels=labels))
    check(q,meta["plans"],0)
    d=energy(decode(q[76:],t),w,o,q[:76],t)
    print("extra 426",d,flush=True)
    meta['initial']=d;store_screen('extra426',q[76:],w,o,t,q[:76],meta)
if __name__=="__main__":
    rank_probe()
    st=setup(0,pairs(),8)
    for k in [32,38,44]:
        for r in [-1,6]:
            adapt(st,k,r,7200+k)