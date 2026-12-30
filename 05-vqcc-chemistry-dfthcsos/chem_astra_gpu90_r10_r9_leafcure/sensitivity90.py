# SPDX-License-Identifier: Apache-2.0
"""Conditional free-angle prices for blocks with one row per rho.
All columns in a row are expressed in an orthonormal tangent frame before
Cholesky, so the floor is epsilon*diag(H), rather than absolute damping.
"""
import numpy as np
from scipy.linalg.lapack import dpotrf,dpotri
I,J=np.tril_indices(76)
SC=np.sqrt(1.+(I!=J))
EPS=1e-6
def carrier(u,w):
    r,b,c=w.shape
    p=u.reshape(r,b,76)
    # Packed lower triangle of A_i=sum_c w_ic X_rc
    a=w@(w.transpose(0,2,1)@(p[:,:,I]*p[:,:,J]*SC))
    norm=np.linalg.norm(a,axis=2)
    return a/np.maximum(norm[:,:,None],1e-30),norm
def masks(edges):
    m=np.eye(76,dtype=np.int8)
    l,r=np.empty((2,75,76),np.int8)
    for k in range(74,-1,-1):
        a,b=edges[k]
        l[k],r[k]=m[a],m[b]
        m[a]+=m[b]
    assert (m[0]==1).all()
    return l,r
def angles(u,edges):
    v=u.copy()
    th=np.empty((len(v),75))
    for k in range(74,-1,-1):
        i,j=edges[k]
        th[:,k]=np.arctan2(v[:,j],v[:,i])
        v[:,i]=np.hypot(v[:,i],v[:,j])
    return th
def block_frame(th,edges):
    # Supports arbitrary signs, including a zero-mass subtree.
    n=len(th)
    sup=np.broadcast_to(np.eye(76),(n,76,76)).copy()
    out=np.empty((n,75,76))
    c,s=np.cos(th),np.sin(th)
    for k in range(74,-1,-1):
        a,b=edges[k]
        out[:,k]=c[:,k,None]*sup[:,b]-s[:,k,None]*sup[:,a]
        sup[:,a]=c[:,k,None]*sup[:,a]+s[:,k,None]*sup[:,b]
    return sup[:,0],out
def matrix(u,v,a):
    r=len(u)
    V=v.reshape(-1,76)
    unpack=np.empty((r,76,76))
    unpack[:,I,J]=unpack[:,J,I]=a/SC
    # z[i,p,j]=<v_ip,A_j u_i>
    z=(v@(u@unpack).transpose(1,2,0)).reshape(-1,r)
    vu=V@u.T
    z=z.repeat(75,axis=1)
    vu=vu.repeat(75,axis=1)
    h=(V@V.T)*np.kron(u@u.T,np.ones((75,75)))+vu*vu.T
    h*=np.kron(a@a.T,np.ones((75,75)))
    h+=2*z*z.T
    return h
def prices_cpu(th,w,edges,free=None,validate=False,pre=None):
    r,b,_=w.shape
    from table_prep77 import reconstruct_u_vectors
    u=reconstruct_u_vectors(th/np.pi,edges)
    A,norm=carrier(u,w) if pre is None else pre
    l,rr=masks(edges)
    scale2=4*norm.ravel()[:,None]**2*((u*u)@(l+rr).T)
    result=np.zeros_like(th)
    tests={}
    for col in range(b):
        ix=np.arange(r)*b+col
        y,v=block_frame(th[ix],edges)
        H=matrix(y,v,A[:,col])
        alive=(scale2[ix]>1e-35)
        if free is not None: alive&=free[ix]
        idx=np.flatnonzero(alive)
        if not len(idx):continue
        if validate and col==0:
            # Independent explicit packed Jacobian Gram on all angles in block zero.
            p=y.repeat(75,axis=0)
            q=v.reshape(-1,76)
            d=(p[:,I]*q[:,J]+p[:,J]*q[:,I])*SC
            af=A[:,col].repeat(75,axis=0)
            da=d@af.T
            direct=.5*((d@d.T)*(af@af.T)+da*da.T)
            tests['gram_max_abs']=float(abs(direct-H).max())
            assert tests['gram_max_abs']<1e-10
        h=H if len(idx)==len(H) else H[np.ix_(idx,idx)]
        h.flat[::len(h)+1]*=1+EPS
        if validate and col==0:
            base=h.copy()
        fac,info=dpotrf(h.T,lower=1,clean=0,overwrite_a=1)
        assert not info
        inv,info=dpotri(fac,lower=1,overwrite_c=1)
        assert not info
        if validate and col==0:
            tests['inverse_diag_max_abs']=float(np.max(np.abs(np.diag(np.linalg.inv(base))-np.diag(inv))))
            assert tests['inverse_diag_max_abs']<1e-7
        g=np.zeros(75*r)
        g[idx]=scale2[ix].ravel()[idx]/inv.diagonal()
        result[ix]=g.reshape(r,75)
    return result,tests

