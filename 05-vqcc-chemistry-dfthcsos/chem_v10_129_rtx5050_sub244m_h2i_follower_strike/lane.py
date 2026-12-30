# SPDX-License-Identifier: Apache-2.0
# From #123. Lane projection ported for #129.
import numpy as np
def quad(n):
    return np.array([[i,i+1,i+8,i+9] for a in range(0,n,16) for i in [a,a+2,a+4] if i+9<n],int)
def lane(q,g,h,k,rng,free_pair=True):
    # The low k coefficients form an identity. Random cross-terms on the other bits.
    n,width=q.shape
    p=np.r_[1<<np.arange(k),rng.integers(1,1<<k,size=6-k)]
    lut=np.bitwise_xor.reduce(((np.arange(64)[:,None]>>np.arange(6))&1)*p,axis=1)
    domain=np.arange(64)
    idx=domain^domain[:,None]
    dx=((domain+32)%64-32)-((q.astype(int)[:,:,None]+64)%128-64)
    a=h[:,:,None]*dx**2
    price=np.maximum(.08*a,a+g[:,:,None]*dx)
    if width==2 and free_pair:
        # Minimize over the free lane label at each address using delta prices.
        delta=np.empty((n,64));root=np.empty((n,64),dtype='u1')
        for s in range(0,n,160):
            v=price[s:s+160,0,:,None]+price[s:s+160,1][:,idx]
            delta[s:s+160]=v.min(1);root[s:s+160]=v.argmin(1)
        Q=quad(n)
        cost=np.empty((n,1<<k));words=np.empty((n,1<<k),int)
        for t in range(1<<k):
            code=np.flatnonzero(lut==t)
            L=len(code);mix=np.arange(L)[:,None]^np.arange(L)
            a=delta[:,code]
            cost[:,t]=a.min(1)
            words[:,t]=code[a.argmin(1)]
            first=a[Q[:,0],:,None]+a[Q[:,1]][:,mix]
            second=a[Q[:,2],:,None]+a[Q[:,3]][:,mix]
            both=first.min(1)+second.min(1)
            pick=both.argmin(1)
            r=np.arange(len(Q))
            u=first.argmin(1)[r,pick];v=second.argmin(1)[r,pick]
            cost[Q,t]=both.min(1)[:,None]/4
            words[Q,t]=code[np.stack((u,u^pick,v,v^pick),1)]
        chosen=np.add.reduceat(cost,np.arange(0,n,16),axis=0).argmin(1)[np.arange(n)//16]
        d=words[np.arange(n),chosen]
        f=root[np.arange(n),d]
        out=np.stack((f,d^f),1)
        return (out|((out&32)<<1)).astype('u1')
    tags=np.arange(1<<k)
    lo=np.stack([price[:,:,lut==i].min(-1) for i in tags],2)
    bank=np.arange(n)//16
    high=np.zeros(((n+15)//16,width),int)
    for it in range(3):
        for j in rng.permutation(width):
            cond=sum(lo[:,i][np.arange(n)[:,None],tags^high[bank,i,None]] for i in range(width) if i!=j)
            possible=np.stack([(cond+lo[:,j,tags^t]).min(-1) for t in tags],1)
            high[:,j]=np.add.reduceat(possible,np.arange(0,n,16),axis=0).argmin(-1)
    center=sum(lo[:,i][np.arange(n)[:,None],tags^high[bank,i,None]] for i in range(width)).argmin(-1)
    need=high[bank]^center[:,None]
    price[lut!=need[:,:,None]]=1e12
    words=price.argmin(-1)
    Q=quad(n)
    # Convolve on each syndrome coset after translating to its linear kernel.
    code=np.flatnonzero(lut==0)
    L=len(code);mix=np.arange(L)[:,None]^np.arange(L)
    roots=need[Q]
    ax=roots[:,:,:,None]^code
    v=price[Q[:,:,None,None],np.arange(width)[None,None,:,None],ax]
    def pair(a,b):
        x=v[:,a,:,:,None]+v[:,b][:,:,mix]
        return x.min(-2),x.argmin(-2)
    first,fi=pair(0,1);second,se=pair(2,3)
    cost=first[:,:,:,None]+second[:,:,mix]
    total=cost.min(-2).sum(1).argmin(-1)
    choose=cost.argmin(-2)[np.arange(len(Q))[:,None],np.arange(width),total[:,None]]
    other=choose^total[:,None]
    u=np.take_along_axis(fi,choose[:,:,None],axis=-1)[:,:,0]
    w=np.take_along_axis(se,other[:,:,None],axis=-1)[:,:,0]
    words[Q]=roots^code[np.stack((u,u^choose,w,w^other),1)]
    assert np.array_equal(lut[words],need)
    return (words|((words&32)<<1)).astype('u1')
