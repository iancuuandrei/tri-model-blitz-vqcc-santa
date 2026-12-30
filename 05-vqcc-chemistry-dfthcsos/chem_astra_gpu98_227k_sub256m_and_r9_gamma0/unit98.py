# SPDX-License-Identifier: Apache-2.0
"""Independent min-cost checks for a mixed four-node chain and a two-word lane."""
from project96 import *
from bank98 import price
from codes import solve as scalar
from hybrids98 import designs
checkenv()
rng=np.random.default_rng(98)
for option in ('H2B3','H1right','H1both'):
    cfg=designs()[option]
    ch=next(t for t in cfg['chains'] if 'first_k' in t)
    width=ch['stop']-ch['start']
    n=13;k=10;mask=255
    P=chain.basis(966+ch['start'],k)
    ch['P']=P.tolist()
    T=rng.integers(1<<k,size=(n,width),dtype='u2')
    q=(rng.integers(-32,32,size=(n,5*width))%128).astype('u1')
    g=rng.normal(size=q.shape);h=rng.uniform(.25,2.,q.shape)
    for floor in (-1.,.02):
        a=project_regular(q,g,h,ch,T,floor)
        tags=np.array([parity(a[:,5*i:5*i+5],P) for i in range(width)]).T
        assert np.all(((tags[:,1]^tags[:,0]^T[:,0]^T[:,1])&mask)==0)
        assert np.all((tags[:,1:]^T[:,1:])==(tags[:,1:2]^T[:,1:2]))
        d=bank.signed(a)-bank.signed(q)
        true=d*(g+h*d)
        if floor>=0:true=np.maximum(true,floor*h*d*d)
        cost=np.zeros((n,1<<k))
        for i in range(width):
            p=slice(i*5,i*5+5)
            book=scalar(q[:,p],g[:,p],h[:,p],P,k,radius=63,floor=floor)
            if not i:book=np.tile(book.reshape(n,4,256).min(1),(1,4))
            cost+=book[np.arange(n)[:,None],np.arange(1<<k)^T[:,i,None]]
        assert np.allclose(true.sum(1),cost.min(1),rtol=1.e-10,atol=1.e-8)
        print(option,width,floor,np.max(abs(true.sum(1)-cost.min(1))))
    assert cfg['projected_ccx']==281+sum({22:237,20:227,'omega':183,None:270}[cfg['batches'].get(i)] for i in range(1,15))
# Zero gradient and feasible constant increments must admit a zero-cost output.
a=(rng.integers(-32,32,size=(32,5))%128).astype('u1')
d=rng.integers(1,64,size=(2,5),dtype='u1').repeat(16,0)
q=np.column_stack((a,bank.physical(a^d,a)))
r=price(q,np.zeros_like(q,dtype=float),np.full(q.shape,.1))
assert np.array_equal(q,r)
bank.materialize(bank.pack5(q[:,:5]^q[:,5:]),GP,12)
print('Mixed-rank oracle, parity and feasible bank tests passed.',cpu_info())
