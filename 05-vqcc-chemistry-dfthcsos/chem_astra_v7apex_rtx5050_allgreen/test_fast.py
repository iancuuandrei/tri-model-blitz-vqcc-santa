# SPDX-License-Identifier: Apache-2.0
import os,importlib,numpy as np
import codes
from time import perf_counter
rng=np.random.default_rng(42)
for k in (6,8,9,10):
    q=(rng.integers(-32,32,(220,10))%128).astype('u1')
    g=rng.normal(size=q.shape);h=rng.random(q.shape)
    h[:10]=0;g[:10]=0
    P=codes.masks(k,77092)
    tags=rng.integers(1<<k,size=len(q),dtype='u2')
    outs=[]
    for v in ('0','1'):
        os.environ['V7_FAST']=v
        importlib.reload(codes)
        t=perf_counter()
        ans=codes.solve(q,g,h,P,k,tags,63,-1)
        outs.append(ans)
        print(k,v,perf_counter()-t)
    assert all(np.array_equal(a,b) for a,b in zip(*outs))
