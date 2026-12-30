# SPDX-License-Identifier: Apache-2.0
"""Paired recovery ablation. Change both terminal blocks, only D14 constrained."""
from chain82 import *
def paired(x,m,L,steps=1024):
    name=f'pair_{m}_{L}';t=time.time()
    H=weighted(x,.12);P=bank.output_basis(m,82)
    r=bank.fit_pair(x.q[:,65:70],x.q[:,70:],H[:,65:70],H[:,70:],P=P,L=L,steps=steps)
    order=r['order'];q=x.q[order].copy();w=x.w.reshape(A-N,-1)[order[N:]-N].reshape(x.w.shape)
    q[:,65:70]=r['prev'];q[:,70:]=r['words']
    assert np.array_equal((q>>6)^((q>>5)&1),GA[:,np.arange(75)%5])
    bank.materialize(bank.pack5(q[:,65:70]^q[:,70:]),P,L)
    assert modes(q[:,65:70],q[:,70:])==(m,L)
    print(name,'project',time.time()-t,r['before'],r['loss'],flush=True)
    q,w,o,fit=stable(x,q,w,x.o,65,its=90,alpha=.065,frac=.015,eta=2.2e-6,rounds=15)
    path='tables/'+name+'.npz'
    store_table(path,q,x.e,w,o)
    save('results/'+name+'.json',dict(m=m,L=L,P=P.tolist(),order=order.tolist(),before=r['before'],
        after=r['loss'],fit=fit,elapsed=time.time()-t,peak=check()))
    return path
if __name__=='__main__':
    x=inputs()
    for spec in sys.argv[1:]:
        m,L=map(int,spec.split(','));readback([paired(x,m,L)])
