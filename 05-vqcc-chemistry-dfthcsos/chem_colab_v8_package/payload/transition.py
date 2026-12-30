# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
# Modified by Astra 96. Extracted math and symbolic functions. See NOTICE.
from grouped import *
def labels(price,low,rounds=3):
    """Exact block descent on G and L, including the final, incomplete bank."""
    n,s=price.shape
    ar=np.arange(s)
    v=np.zeros(((n+15)//16*16,s))
    v[:n]=price
    v=v.reshape(-1,16,s)
    for it in range(rounds):
        mat=sum(v[:,j,ar^b] for j,b in enumerate(low))
        high=mat.argmin(1)
        if it+1==rounds:break
        score=np.zeros((16,s))
        for i,b in enumerate(high): score+=v[i][:,ar^b]
        low=score.argmin(1)
        low^=low[0].copy()
    return (high[:,None]^low[None,:]).ravel()[:n].astype('u2')
def derivatives(raw,q,w,tree):
    u=decode(q,tree)
    y=y_of(u,w)
    r,b,c=w.shape
    err=y.T@y;err-=raw.target
    gy=(y@err).reshape(r,c,-1)
    grad=np.empty((len(q),N));mass=np.empty(len(q))
    for j in range(r):
        sl=slice(b*j,b*j+b)
        a=w[j]@y[c*j:c*j+c];mass[sl]=(a*a).sum(1)
        grad[sl]=2*(unpack(w[j]@gy[j])@u[sl,:,None])[:,:,0]
    g,amp=chart_gradient(q,tree,grad)
    return u,y,err,g/STEP,mass[:,None]*amp**2
