# Modified 2026 by V7-APEX contributors.
# SPDX-License-Identifier: Apache-2.0
"""Verified complete synthetic paths, with the first gauge write and physical zero padding.
The common six-dimensional low space contains four address bits and two quadratic terms.
"""
from fusion80 import *
from trace80 import record
class Narrow(BankBuilder):
    def open_low(self,mons,vec,lo_anf):
        mons=[1,2,4,8,3,12,10]
        assert all(not x&~sum(1<<k for k in [0]+mons) for x in lo_anf)
        super().open_low(mons,vec,lo_anf)

def narrow(prev,post,G,seed,use_gauge=True):
    n,j=prev.shape;H=len(G)
    old=(prev>>6)^((prev>>5)&1);new=(post>>6)^((post>>5)&1)
    toggle=np.flatnonzero(np.any(old!=new,axis=0)).tolist()
    d=payload(prev)^payload(post)
    M=np.zeros((H,16),'u8');M.ravel()[:n]=d
    # Complete a truncated bank with the unique chosen coefficient extension (zero for unobserved pivots).
    mon=[1,2,4,8,3,12];C=[packed((np.arange(16)&k)==k) for k in mon]
    for h in range(H):
        K=min(16,n-16*h)
        if K==16:continue
        row=M[h].copy()
        coef=[row[0]];ids=[0]
        for k in mon:
            if k<K:
                q=int(row[k])
                for i,x in zip(ids,coef):
                    if i&k==i:q^=int(x)
                ids.append(k);coef.append(np.uint64(q))
        for l in range(K,16):
            M[h,l]=np.bitwise_xor.reduce([x for k,x in zip(ids,coef) if l&k==k])
    lo,hi,X,idx,fan,L=decompose(M,16,j)
    assert L==6
    pairs=[]
    for b,s in enumerate(fan):
        Z=(X>>b)&1
        f=[packed(Z[:,k]) for k in mon[:4]]+[packed(Z[:,3]^Z[:,1]^Z[:,2]),packed(Z[:,12]^Z[:,4]^Z[:,8])]
        for a,k in [(0,4),(2,5),(1,3)]:
            if f[a] or f[k]:pairs.append((s,C[a],C[k],f[a],f[k]))
    x,y=bilinear(lo,hi,pairs,j)
    cb=Narrow(n,j,16,G,np.arange(H),0,0,seed,use_gauge and not toggle)
    if toggle:
        for i in toggle:
            cb.out.append(cb.gw[i]);y.append(packed(G[:,i]))
    # Limit the live high cache to the actual low population for the narrow chart.
    cb.limit+=8
    cb.compile([pairs],x,y)
    return cb.ops,dict(A=n,J=j,m=len(idx),L=L,H=H,low=cb.low_cost,high=cb.high_cost,writes=len(pairs),ccx=cb.cc,solver='six_monomials',seed=seed)

def encode(x,j,m):
    rng=random.Random(801)
    out=np.zeros_like(x)
    for off,width,r in [(0,18,m//2),(18,6*j-18,m//2)]:
        for i in range(width):
            p=1<<i if i<r else rng.randrange(1,1<<r)
            out|=((np.bitwise_count((x>>off)&p)&1).astype('u8')<<(off+i))
    return out

def chain(n,j,m):
    H=(n+15)//16;G=high_label(H,j)
    a=np.arange(n);v=a%16;h=a//16;g=G[h]
    prev=np.zeros((n,j),'u1')
    rng=np.random.default_rng(1280+n+j+m)
    rows=[]
    for k in range(math.ceil(75/j)):
        # No identical-row prior. Independent high-bank intercepts and six bank-specific coefficients.
        X=rng.integers(0,1<<(6*j),(H,7),dtype='u8')
        X[0,1:]=0
        y=X[h,0].copy()
        for b,z in enumerate([1,2,4,8,3,12],1):y^=X[h,b]*((v&z)==z)
        post=words(encode(y,j,m),j,g)
        if j==6 and k==12:post[:,3:]=0
        ops,s=narrow(prev,post,G,80+k)
        assert s['m']==m
        r=record(f'chain_{n}_{j}_{m}_{k}',ops,prev,post,dict(s,k=k))
        rows.append(r);prev=post
    assert j!=6 or not prev[:,3:].any()
    z=dict(A=n,J=j,m=m,L=6,ccx_pass=sum(r['ccx'] for r in rows),first=rows[0]['ccx'],last=rows[-1]['ccx'],
       interior_min=min(r['ccx'] for r in rows[1:-1]),interior_max=max(r['ccx'] for r in rows[1:-1]),
       distinct_final=len(np.unique(prev,axis=0)),max_q=max(r['nq'] for r in rows),peak=check())
    print(z,flush=True)
    save(f'results/chain_{n}_{j}_{m}.json',dict(summary=z,loaders=rows))
    return z
if __name__=='__main__':
    for n,j,m in [(1473,6,18),(1473,6,20),(1346,6,18),(1219,6,20),(1473,5,14),(1840,6,14),(1473,6,24),(1473,5,24),(1346,6,24),(1840,6,18)]:
        if not Path(f'results/chain_{n}_{j}_{m}.json').exists():chain(n,j,m)


