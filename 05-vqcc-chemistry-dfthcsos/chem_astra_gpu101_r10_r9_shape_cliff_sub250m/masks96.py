# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Short-island parity maps. Use complementary lane subspaces and test actual discrete prices."""
import numpy as np
from itertools import combinations
from resources import rank
from codes import solve
from chain import basis
# Irreducible polynomials in degrees 4,5,6.
def spread(k,rng):
    p=k//2
    assert k in (8,10,12)
    red={4:19,5:37,6:67}[p]
    def mul(a,b):
        x=0
        while b:
            if b&1:x^=a
            a<<=1;b>>=1
            if a>>p:a^=red
        return x
    resp=[]
    for slope in rng.choice(1<<p,5,replace=False):
        row=[]
        while len(row)<p:
            a=int(rng.integers(1,1<<p));u=a|(mul(a,int(slope))<<p)
            if rank(row+[u])==len(row)+1:row.append(u)
        while len(row)<6:
            u=int(rng.integers(1,1<<k))
            if rank(row+[u])==len(row)+1:row.append(u)
        resp.append(row)
    for a,b in combinations(resp,2):assert rank(a[:p]+b[:p])==k
    return np.array(resp,'u2')
def sample(ch,ref,k,x,g,h,seed):
    # The screen never consults a chemistry score. It uses actual endpoint curvature and
    # a uniform distribution over legal target syndromes before assignment.
    if k==14:return ref,{}
    rng=np.random.default_rng(seed)
    q=np.r_[rng.choice(76,33,replace=False),76+rng.choice(len(x)-76,83,replace=False)]
    qx=x[q];gg=g[q];hh=h[q]
    n=len(q);r=np.arange(n)
    size=1<<k
    tag=rng.integers(size,size=(n,3,7),dtype='u2')
    def score(p):
        if qx.shape[1]==10:
            prices=solve(qx,gg,hh,np.vstack([p,p]),k,radius=63,floor=.02)
            t=np.mean(prices**.61,axis=1)
        else:
            assert qx.shape[1]==15
            costs=[solve(qx[:,j:j+5],gg[:,j:j+5],hh[:,j:j+5],p,k,radius=63,floor=.02) for j in (0,5,10)]
            t=np.zeros(n)
            for i in range(tag.shape[-1]):
                trial=sum(a[r[:,None],tag[:,j,i,None]^np.arange(size)] for j,a in enumerate(costs))
                t+=trial.min(1)**.61
        return float(np.mean(t[:33]))*.46+float(np.mean(t[33:]))
    first=score(ref);best=(first,ref,'control')
    for i in range(14 if k<12 else 6):
        p=spread(k,rng) if i%3!=2 else basis(int(rng.integers(1<<24)),k)
        cost=score(p)
        if cost<best[0]:best=(cost,p,('spread' if i%3!=2 else 'dense')+str(i))
    return best[1],dict(reference=first,chosen=best[0],source=best[2])

