# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss()
from ten96 import *
from chain import basis
rng=np.random.default_rng(216)
for k in (8,10,12,14):
    P=np.tile(basis(96+k,k),(2,1))
    q=(rng.integers(-32,32,(11,10))%128).astype('u1')
    g=rng.normal(size=q.shape);h=rng.random(q.shape)
    for floor in (-1.,.02):
        a=original(q,g,h,P,k,radius=63,floor=floor)
        b=solve(q,g,h,P,k,radius=63,floor=floor)
        assert np.allclose(a,b,rtol=1.e-12,atol=1.e-11)
        goal=rng.integers(1<<k,size=len(q))
        y,val=solve(q,g,h,P,k,goal,63,floor)
        assert np.allclose(val,a[np.arange(len(q)),goal],rtol=1.e-12,atol=1.e-11)
        d=((y.astype(int)+32)%64)-((q.astype(int)+32)%64)
        true=g*d+h*d*d
        if floor>=0:true=np.maximum(true,floor*h*d*d)
        assert np.allclose(val,true.sum(1),rtol=1.e-12,atol=1.e-11)
        print(k,floor,a.size,np.max(abs(a-b)))

