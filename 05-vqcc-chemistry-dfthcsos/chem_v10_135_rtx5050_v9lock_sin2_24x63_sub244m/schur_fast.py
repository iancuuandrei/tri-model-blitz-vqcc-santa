# SPDX-License-Identifier: Apache-2.0
"""Local weight-eliminated Gauss-Newton diagonal for one or more groups.

Angles use radians. du has shape (..., B, K, N). w has (..., B, C).
No N^2 projector table or BC-dimensional normal matrix is needed.
"""
import numpy as np

def derivatives(rows,edges):
    """Tangents at real rows on the all-positive incoming subtree chart.
    Compute with a forward rotation sweep so a zero subtree remains legal.
    """
    from shared_residue import chart
    shape=rows.shape
    x,_,_=chart(rows.reshape(-1,shape[-1]),edges)
    theta=x*np.pi/64
    U=np.zeros_like(rows.reshape(-1,shape[-1]))
    U[:,0]=1.
    D=np.zeros((len(U),len(edges),shape[-1]))
    for j,(p,c) in enumerate(edges):
        cs=np.cos(theta[:,j]); sn=np.sin(theta[:,j])
        U[:,c]=U[:,p]*sn
        U[:,p]*=cs
        D[:,:j,c]=D[:,:j,p]*sn[:,None]
        D[:,:j,p]*=cs[:,None]
        D[:,j,p]=-U[:,c]
        D[:,j,c]=U[:,p]
    return U.reshape(shape),D.reshape(*shape[:-1],len(edges),shape[-1])

def schur_numpy(u,w,du,eps=0.,block=16):
    if eps<0: raise ValueError('negative ridge')
    u,w,du=(np.asarray(a,float) for a in (u,w,du))
    if u.ndim>2:
        b,n=u.shape[-2:]
        out=[schur_numpy(a,z,t,eps,block) for a,z,t in
             zip(u.reshape(-1,b,n),w.reshape(-1,b,w.shape[-1]),du.reshape(-1,b,*du.shape[-2:]),strict=True)]
        return np.stack(out).reshape(*u.shape[:-1],du.shape[-2])
    from scipy.linalg import solve_triangular
    overlap=u@u.T
    gram=overlap**2
    L=np.linalg.cholesky(gram+eps*np.eye(len(u)))
    g2=np.einsum('ic,cd,id->i',w,w.T@gram@w,w,optimize=True)
    ans=np.empty(du.shape[:2])
    for j in range(0,len(u),block):
        sl=slice(j,j+block)
        d=du[sl]
        cross=2*(d@u.T)*overlap[sl,None,:]
        norm=2*(np.einsum('ikn,ikn->ik',d,d)*overlap.diagonal()[sl,None]+
                np.einsum('ikn,in->ik',d,u[sl])**2)
        a=solve_triangular(L,cross.reshape(-1,len(u)).T,lower=True,check_finite=False)
        ans[sl]=2*g2[sl,None]*(norm-np.einsum('ij,ij->j',a,a).reshape(norm.shape))
    return ans

def schur_torch(u,w,du,eps=0.,block=16):
    """Batched differentiable CPU/CUDA kernel, dtype/device of u."""
    import torch
    if eps<0: raise ValueError('negative ridge')
    overlap=u@u.mT
    G=overlap.square()
    L=torch.linalg.cholesky(G+eps*torch.eye(u.shape[-2],device=u.device,dtype=u.dtype))
    g2=(w*(w@(w.mT@G@w))).sum(-1)
    result=[]
    for j in range(0,u.shape[-2],block):
        sl=slice(j,j+block)
        d=du[...,sl,:,:]
        cross=2*(d@u.mT.unsqueeze(-3))*overlap[...,sl,None,:]
        n=2*(d.square().sum(-1)*overlap.diagonal(dim1=-2,dim2=-1)[...,sl,None]+
             (d*u[...,sl,None,:]).sum(-1).square())
        a=torch.linalg.solve_triangular(L,cross.flatten(-3,-2).mT,upper=False)
        result.append(2*g2[...,sl,None]*(n-a.square().sum(-2).reshape_as(n)))
    return torch.cat(result,-2)
