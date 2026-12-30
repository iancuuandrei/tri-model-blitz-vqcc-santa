# SPDX-License-Identifier: Apache-2.0
from lab138 import *
ORDER=np.array([0,1,2,4,8,3,5,6,9,10,7,11,12,13,14,15])
BASIS=((np.arange(16)[:,None]&ORDER)==ORDER).astype('u1')
MODES=[(1,m,15) for m in (20,15,10,5)]+[(2,30,L) for L in (12,10,8,6,4,1)]+[(3,m,L) for m in (20,15,10) for L in (12,6,4,1)]
def projector(weights,L):
    # Independent row restrictions form a matroid. Greedy selects
    # a maximum-weight basis, then solve all five lanes over GF(2).
    n=len(weights)
    if set(range(n))<=set(ORDER[:L]):return np.eye(n,dtype='u1')
    b=BASIS[:n,:L].copy()
    a=np.eye(n,dtype='u1')
    rows=np.argsort(-weights,kind='stable')
    selected=[]
    for i in rows:
        nz=np.flatnonzero(b[i])
        if not len(nz):continue
        pivot=nz[0]
        use=b[:,pivot].astype(bool)
        use[i]=False
        b[use]^=b[i];a[use]^=a[i]
        selected.append(i)
        if len(selected)==L:break
    assert len(selected)==sum(int(x<n) for x in ORDER[:L])
    P=np.zeros_like(a);P[:,selected]=a[:,selected]
    for i in selected:P[i]=0;P[i,i]=1
    assert np.array_equal((P@BASIS[:n,:L])&1,BASIS[:n,:L])
    return P
class Table:
    def __init__(self,r):
        self.r=r
        self.z=dict(np.load(f'rows{r}.npz'));self.q=self.z['q']
        self.a=len(self.q);self.h=np.arange(self.a)%128
        self.M=self.z['M'][self.z['perm']]
        self.Y=self.z['bank']
        self.cache={}
        self.ids=np.arange(self.a).reshape(-1) 
        self.buckets={n:np.flatnonzero(np.bincount(self.h)==n) for n in np.unique(np.bincount(self.h))}
    def projections(self,j,L,n):
        if (j,L,n) not in self.cache:
            ids=self.buckets[n][:,None]+128*np.arange(n)
            self.cache[j,L,n]=ids,np.stack([projector(w,L) for w in self.M[ids,j]])
        return self.cache[j,L,n]
    def make(self,fi,nj,m,L):
        z=self.z;stiff=z['stiff'][fi]
        js=np.argsort(((~stiff)*self.Y).sum(0),kind='stable')[:nj]
        q=self.q.copy().reshape(self.a,15,5)
        step=1<<(6-m//5)
        prev=np.zeros((self.a,5),'u1')
        for j in range(15):
            if j in js:
                use=~stiff[self.h,j]
                if step>1:
                    # Nearest signed legal point with the preceding residue.
                    t=(q[:,j].astype('i2')+32)%128-32
                    res=(prev%step).astype('i2')
                    v=np.clip(np.rint((t-res)/step),-32//step,32//step-1).astype('i2')*step+res
                    q[use,j]=(v[use]%128).astype('u1')
                delta=q[:,j]^prev
                for n,hh in self.buckets.items():
                    if set(range(n))<=set(ORDER[:L]):continue
                    ids,P=self.projections(j,L,n)
                    active=~stiff[hh,j]
                    ii=ids[active]
                    data=delta[ii]
                    out=np.zeros_like(data)
                    for i in range(n):
                        out^=data[:,i,None,:]*P[active,:,i,None]
                    q[ii,j]=prev[ii]^out
                assert not np.any((q[use,j]^prev[use])%step)
                assert np.array_equal(q[~use,j],self.q[~use,j*5:j*5+5])
            prev=q[:,j]
        assert not np.any((q^(q>>1))&32)
        return q.reshape(self.a,75),js
def cases():
    for nj in [7,15,10,14]:
        for fi in [4,0,2,1,3]:
            for mode,m,L in MODES:
                for r in [15,11]:
                    yield r,fi,nj,mode,m,L
def label(r,fi,nj,mode,m,L):
    return f'{r}_f{[15,20,25,35,50][fi]}_n{nj}_mode{mode}_m{m}_L{L}'
