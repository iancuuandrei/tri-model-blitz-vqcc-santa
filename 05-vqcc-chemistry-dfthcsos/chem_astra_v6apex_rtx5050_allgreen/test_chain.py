# SPDX-License-Identifier: Apache-2.0
"""Independent randomized test of exact pricing, chart signs, partial banks and inverse."""
import numpy as np
from chain import *
from verify_tables import ranks
from schedule import plant_sign_gauge
from physics import decode,chart_gradient
from time import perf_counter
def test(nf,seed=60,r=2,b=31,k=6):
    t=perf_counter();rng=np.random.default_rng(seed)
    n=76+r*b
    q=(rng.integers(-32,32,(n,75))%128).astype('u1')
    tree=np.array([((i-1)//2,i) for i in range(1,76)])
    w=rng.normal(size=(r,b,7))
    g=rng.normal(size=q.shape)*.001
    h=rng.uniform(.012,.8,size=q.shape)
    chains=make_book(nf,seed,k)
    out,ww,meta=design(q,g,h,tree,w,chains,seed,rounds=(3 if r==2 else 1),tries=1)
    T=np.array(meta['labels'],'u2')
    assert np.array_equal(ww.reshape(-1,7),w.reshape(-1,7)[np.array(meta['order'][76:])-76])
    off=planted_shift(n);can=canonical(out,tree,off)
    post,_=plant_sign_gauge(can,tree,5,meta['gauge'])
    assert np.array_equal(post,out^off)
    check(post,meta['plans'])
    widths=ranks(post,16)
    assert sum(x<=24 for x in widths[1:])==nf
    t1=perf_counter()
    # Direct comparison of rewrite Jacobians against physical angle derivatives.
    v=rng.normal(size=(n,76))
    z,d,s=frame(q,tree,off)
    g0,h0=chart_gradient(q,tree,v)
    g1,h1=chart_gradient(z,tree,v*s[:,None])
    assert np.max(abs(g1-g0*d))<1e-12
    assert np.max(abs(abs(h1)-abs(h0)))<1e-12
    # Compare one two-batch chain with the original 10-word trellis optimum.
    if nf<=6:
        p=meta['plans'][0];a=p['idx']
        goal=p['labels']
        orig,p1=solve(q[:,a],g[:,a],h[:,a],np.array(p['P']),k,goal,63,-1.)
        pr,_,_=project(q,g,h,chains,T)
        delta=signed(pr[:,a])-signed(q[:,a])
        p2=((g[:,a]+h[:,a]*delta)*delta).sum(1)
        assert np.allclose(p1,p2,rtol=1.e-10,atol=1.e-10)
    print(nf,k,n,widths,'%.3fs'%(t1-t),flush=True)

if __name__=='__main__':
    for n in (4,6,8,10,12,14):test(n)
    test(8,67,k=7)
    test(12,65,r=11,b=127)
