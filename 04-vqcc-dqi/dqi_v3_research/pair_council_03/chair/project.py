# SPDX-License-Identifier: Apache-2.0
"""Search a bounded set of changes of coordinate for additional rank witnesses."""
from degree import family,prod,np,inverse
for k in (34,35):
    t,x,g=family(k)
    for shift in ([0,1,2,7] if k==34 else [0,1]):
        z=x^shift
        y=inverse(z[np.all(z!=0,axis=1)])
        best=(0,0,0)
        for j in range(1,4096,64):
            d=np.arange(j,min(4096,j+64),dtype=np.int32)
            values=prod(y[None,:,:],d[:,None,None])
            minima=np.partition(values,1,axis=2)[:,:,:2]
            s=minima[:,:,0] if k==34 else minima[:,:,0]^minima[:,:,1]
            u,v=np.unravel_index(s.argmax(),s.shape)
            best=max(best,(int(s[u,v]),int(d[u]),int(v)))
        print(k,shift,best,flush=True)
