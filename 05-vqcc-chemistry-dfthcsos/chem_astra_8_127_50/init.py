# SPDX-License-Identifier: Apache-2.0
"""Spectral start from the official pair matrix with blockwise rank-one pursuit."""
from chem import problem, square, pack, exact, tree, N
import numpy as np
from pathlib import Path
import time,sys

def spectral(G):
    cache=Path('spectral.npz')
    if not cache.exists():
        a,q=np.linalg.eigh(G)
        print('spectrum',a[-1],a[0],[(s,np.linalg.norm(a[:-s])) for s in (384,396,400,405,408)],flush=True)
        np.savez(cache,a=a,q=q)
    with np.load(cache) as f:
        return f['a'],f['q']

def pursuit(f, n):
    # Orthogonal matching pursuit in each block. SVD compresses the residual
    # over copies, then the best projector in a leading principal direction
    # is refined by the quartic power method on all copies.
    R,C,P=f.shape
    d=f.copy()
    u=np.empty((R,n,N))
    basis=np.empty((R,n,P))
    for k in range(n):
        _,v=np.linalg.eigh(d@d.transpose(0,2,1))
        m=square((v[:,:,-1,None].transpose(0,2,1)@d)[:,0])
        vals,e=np.linalg.eigh(m)
        w=e[np.arange(R),:,np.abs(vals).argmax(1)]
        for p in range(3):
            alpha=(d@pack(w)[:,:,None]).transpose(0,2,1)
            y=(square((alpha@d)[:,0])@w[:,:,None])[:,:,0]
            w=y/np.maximum(np.linalg.norm(y,axis=1,keepdims=True),1e-14)
        u[:,k]=w
        z=pack(w)[:,:,None]
        if k:
            b=basis[:,:k]
            z-=b.transpose(0,2,1)@(b@z)
        z/=np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-14)
        basis[:,k]=z[:,:,0]
        d-=(d@z)*z.transpose(0,2,1)
        if k%25==0:print('pursuit',k,np.linalg.norm(d),flush=True)
    b=pack(u)
    w=np.linalg.solve(b@b.transpose(0,2,1)+np.eye(n)*1e-6,b@f.transpose(0,2,1))
    return u,w

def initialize(r,b,c):
    G=problem()['G']
    a,q=spectral(G)
    # Row pivoting on the spectral square root yields a rotated Cholesky basis.
    from scipy.linalg import qr
    v=(np.sqrt(a[-r*c:])*q[:,-r*c:]).T
    Q,_,p=qr(v,pivoting=True,mode='economic',check_finite=False)
    y=(Q.T@v).reshape(r,c,-1)
    u,w=pursuit(y,b)
    print('start',r,b,c,exact(u,w,G),flush=True)
    np.savez(f'init{r}_{b}_{c}.npz',u=u,w=w,edges=tree())
if __name__=='__main__':
    initialize(*map(int,sys.argv[1:]))
