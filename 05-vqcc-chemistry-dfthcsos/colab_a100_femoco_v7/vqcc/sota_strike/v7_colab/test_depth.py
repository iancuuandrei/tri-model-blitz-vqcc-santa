# SPDX-License-Identifier: Apache-2.0
from prepare83 import *
from orientation import protected_tree
from working_set import peak_rss
import time
e=protected_tree()
rng=np.random.default_rng(42);n=76+2*127
q=(rng.integers(-32,32,(n,75))%128).astype('u1')
h=rng.uniform(size=q.shape)
g=rng.standard_normal(q.shape)*h*.2
w=rng.normal(size=(2,127,37))
for k in (6,8,10,12,14):
    start=time.time()
    if k<=8:
        ch=chain.make_book(11,690,k)
        x,ww,meta=chain.design(q,g,h,e,w,ch,690,rounds=2,tries=1)
    else:x,ww,meta=direct_sum(q,g,h,e,w,11,k,690,2,1)
    y=x^planted_shift(n);pure(y)
    mL=[modes(y[:,i-5:i],y[:,i:i+5]) for i in range(20,75,5)]
    assert all(m==30-k for m,L in mL)
    chain.check(y,meta['plans'])
    print(k,mL[0],round(time.time()-start,2),peak_rss())
