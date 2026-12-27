# SPDX-License-Identifier: Apache-2.0
"""Relabel directions within each group. Match parity checks to the low address."""
from loader import *
from scipy.optimize import linear_sum_assignment
from itertools import product,combinations

def groups(z):
    r,b,c=z['W'].shape
    return [(0,76)]+[(76+i*b,76+i*b+b) for i in range(r)]
def positions(k,m):
    return [i for i in range(max(0,(k-1)*6),min(75,6*k+6)) if m>>(i%6)&1]
def labels(q,dead,config):
    forced=np.zeros(len(q),int);mask=forced.copy()
    for j,(k,m) in enumerate(config):
        cols=positions(k,m)
        forced|=(np.bitwise_xor.reduce(q[:,cols],axis=1)&1)<<j
        mask|=(~dead[:,cols].any(1)).astype(int)<<j
    return forced,mask
def assignment(forced,mask,g,req):
    s,e=g
    M=(forced[s:e,None]^req[None,s:e])&mask[s:e,None]
    x,y=linear_sum_assignment(M!=0)
    return int(np.count_nonzero(M[x,y])),s+np.argsort(y)
def search(z,ds,tries=10000):
    q=z['angle_words'];dead=deadmask(q,z['tree_edges'])
    gs=groups(z);rng=np.random.default_rng(433)
    N=len(q)
    pool=[[m for m in range(1,64) if m.bit_count()>=4] for k in ds]
    pred=[{m:labels(q,dead,[(k,m)]) for m in layer} for k,layer in zip(ds,pool)]
    best=(N,)
    for it in range(tries):
        masks=[63 if it==0 or rng.random()<.30 else int(rng.choice(layer)) for layer in pool]
        f=sum(a[m][0]<<j for j,(a,m) in enumerate(zip(pred,masks)))
        t=sum(a[m][1]<<j for j,(a,m) in enumerate(zip(pred,masks)))
        req=np.arange(N)%8
        if it:req^=rng.integers(0,8,size=(N+7)//8).repeat(8)[:N]
        fail=[];orders=[]
        for g in gs:
            n,order=assignment(f,t,g,req)
            fail.append(n);orders.append(order)
            if sum(fail)>=best[0]:break
        if sum(fail)<best[0]:
            best=(sum(fail),masks,req,fail,np.concatenate(orders))
            print('match',ds,it,masks,fail,sum(fail),flush=True)
            if not best[0]:break
    return best
if __name__=='__main__':
    z=dict(np.load(sys.argv[1]+'.npz'))
    for ds in ((7,9,11),(8,10,12),(7,10,12),(6,9,11)):
        result=search(z,ds,1200)
        if result[0]==0:break
