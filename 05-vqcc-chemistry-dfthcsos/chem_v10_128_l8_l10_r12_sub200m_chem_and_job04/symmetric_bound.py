# SPDX-License-Identifier: Apache-2.0
"""Dual lower bound using skew multipliers for the symmetry of Y_NN."""
from campaign import *
best=min((x for x in json.loads(Path('core_bound.json').read_text())['rows'] if x['n']==15),key=lambda x:x['combined'][1])
p=best['periph']
ix=np.flatnonzero(np.isin(I,p)|np.isin(J,p))
m=np.load(MP,mmap_mode='r')
a=m[np.ix_(ix,ix)]
del m
g=np.load('gram.npy',mmap_mode='r')
cc=2*(g[np.ix_(ix,ix)]-a@a.T)
del g
z=np.zeros_like(a)
values=[]
rate=.5
highest=0.
bestz=z.copy()
for i in range(22):
    b=a+z
    vals,v=np.linalg.eigh(cc+b@b.T)
    obj=vals[:-144].sum()-np.einsum('ij,ij',z,z)
    bound=float(np.sqrt(max(0,obj)*1.e6+best['core_tail']**2))
    values.append(bound)
    if bound>highest:
        highest=bound
        bestz=z.copy()
        q=v[:,-144:]
        h=q@(q.T@b)
        ascent=h.T-h
        rate=min(.5,rate*1.2)
    else:rate*=.5
    z=bestz+rate*ascent
emit('symmetric_bound',dict(periph=p,rank=144,best=highest,trace=values))
