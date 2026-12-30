# SPDX-License-Identifier: Apache-2.0
"""A/B constraints for dropping a virtual MAIN suffix column."""
from common import *
from time_span import Lin,pack
def data():
    return np.fromfile(BASE/'scratch/mux65.bin',dtype=np.dtype([('x','<i4'),('k','i4'),('c','i4'),('m','u4'),('q','i8',(4,))]))
def fit(matrix,z):
    n=len(z);L=Lin(n,True)
    for i,w in enumerate(matrix.T):
        L.add(pack(w),i)
    return len(L.b),L.answer(pack(z))
def inspect():
    a=data()
    ans={}
    for k in (3,4):
        b=a[a['k']==k];v=b['q']
        X=((b['m'][:,None]>>np.arange(30))&1).astype(np.uint8)
        af=(b['m']>>(k-2))&1;bf=(b['m']>>(k-3))&1
        e=(b['m']>>7)&1;f=(b['m']>>(7+k-2))&1
        assert np.all(np.where(e==f,bf,af)==b['c'])
        for name,c in [('actual',v[:,:2]),('optimistic',np.maximum(v[:,:2],v[:,2:]))]:
            r=[]
            for gate in (0,15000000,35000000,50000000,60000000):
                un=np.maximum(c[:,0],c[:,1])<gate;assert not np.any(un)
                forced=np.minimum(c[:,0],c[:,1])<gate
                z=(c[:,0]<gate)[forced]
                rank,idx=fit(X[forced],z)
                opts=[]
                U=X[forced].astype(bool)
                for i in [*range(7),29]:
                    for j in [*range(i+1,7),29]:
                        for h in [None,7,8,7+k-2]:
                            p=U[:,i]^U[:,j]
                            if h is not None:p^=U[:,h]
                            for inv in [0,1]:
                                opts.append((int(np.sum((p^inv)!=z)),i,j,h,inv))
                hit=min(opts,key=lambda x:x[0])
                r.append(dict(threshold=gate,forced=int(sum(forced)),rank=rank,solution=idx,bit_a_misses=int(np.sum(af[forced]!=z)),short=hit))
            print(k,name,[(y['forced'],y['rank'],y['bit_a_misses'],y['short'][0])for y in r])
            ans[f'{k}-{name}']=r
    write('mux65',dict(N=N,retained=len(a),src=sha(BASE/'scratch/mux65.bin'),tests=ans))
if __name__=='__main__':inspect()
