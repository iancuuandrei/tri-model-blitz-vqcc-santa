# SPDX-License-Identifier: Apache-2.0
from structured import *
from tail83 import extend
from orientation import protected_tree,plant
import time,os
from working_set import peak_rss
from trace80 import verify_trace
from chains80 import narrow
from fusion80 import compile80
rng=np.random.default_rng(42)
for n in [1473,1346]:
    z=rng.integers(-32,32,(n,75)).astype(float)
    h=rng.uniform(0.,1.,z.shape);g=h*rng.normal(size=z.shape)*.15
    for m in (22,24):
        t=time.time()
        y,order,book=six_fit(z,h,g,m,2)
        check_six(y,book['lanes'],m)
        a,b,d=six_project(z[order],h[order],m,book['lanes'],g[order],fit_fan=False)
        check_six(a,b,m)
        post,_=plant(a,protected_tree())
        x,y=post[:,65:70],post[:,70:75]
        ops,s=narrow(x,y,((x>>6)^((x>>5)&1))[::16],80)
        assert modes(*extend(x,y))==(m,6)
        print(n,m,'six',modes(*extend(x,y)),verify_trace(ops,x,y)['ccx'],round(time.time()-t,2),peak_rss())
    for m in (22,18,16):
        t=time.time()
        y,order,trace=quad_fit(z,h,m,12,g,1)
        check_quad(y,m,12)
        post,_=plant(y,protected_tree())
        x,y=post[:,65:70],post[:,70:75]
        xx,yy=extend(x,y)
        assert modes(xx,yy)==(m,12)
        ops,s=compile80(xx,yy)
        print(n,m,'quad',modes(xx,yy),verify_trace(ops,x,y)['ccx'],round(time.time()-t,2),peak_rss())

