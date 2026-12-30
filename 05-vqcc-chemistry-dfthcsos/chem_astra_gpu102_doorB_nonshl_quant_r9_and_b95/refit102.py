# SPDX-License-Identifier: Apache-2.0
"""Exact rank-C PSD least squares, conditional on all other blocks. No ridge lift or sign restriction."""
import numpy as np
import gc
I,J=np.tril_indices(76)
SC=np.sqrt(1.+(I!=J))
def pmat(u):return u[:,I]*u[:,J]*SC
def residual(u,w,M):
    p=pmat(u).reshape(*w.shape[:2],-1)
    y=(w.transpose(0,2,1)@p).reshape(-1,len(I))
    return y.T@y-M
def exact(u,w,M,passes=4,tol=1.e-6,stats=None):
    """For P_b with rows vec(u u^T), H_b = (P_b P_b^T)^(-1/2) P_b has orthonormal rows.
    Subtract every other contribution, compress with H_b, keep C positive eigenpairs.
    Orthogonal Procrustes restores the nearest W convention. Sweep in Gauss-Seidel order.
    """
    r,b,c=w.shape
    p=pmat(u)
    k=(u@u.T)**2
    ix=np.arange(r)
    v,l=np.linalg.eigh(k.reshape(r,b,r,b).transpose(0,2,1,3)[ix,ix])
    ok=v>v[:,-1:]*2.e-13
    inv=np.where(ok,1./np.sqrt(v.clip(1e-18)),0.)[:,:,None]*l.transpose(0,2,1)
    root=l*np.sqrt(np.where(ok,v,0.))[:,None,:]
    H=inv@p.reshape(r,b,-1)
    del p,k
    T=((H.reshape(-1,len(I))@M).reshape(r,b,-1)@H.transpose(0,2,1))
    G=(H.reshape(r*b,-1)@H.reshape(r*b,-1).T).reshape(r,b,r,b).transpose(0,2,1,3).copy()
    del H
    G[ix,ix]=0.
    W=w.copy()
    X=root.transpose(0,2,1)@W
    work=G@X[None]
    hist=[]
    for s in range(passes):
        diff=0.
        for j in range(r):
            y=work[j]
            rhs=T[j]-(y@y.transpose(0,2,1)).sum(0)
            rhs=.5*(rhs+rhs.T)
            d,V=np.linalg.eigh(rhs)
            z=V[:,-c:]*np.sqrt(d[-c:].clip(0.))
            cand=inv[j].T@z
            l1,_,r1=np.linalg.svd(cand.T@W[j],full_matrices=False)
            Q=l1@r1
            prev=X[j]@X[j].T
            delta=z@z.T-prev
            gain=-np.sum(delta*(2*(prev-rhs)+delta))
            assert gain>=-1.e-12,(j,gain)
            if gain>0:
                X[j]=z@Q
                W[j]=cand@Q
                work[:,j]=G[:,j]@X[j]
                diff+=gain
        hist.append(diff*1.e6)
        if diff*1.e6<tol:break
    if stats is not None:stats.update(blocks=r,min_eigen=v.min(),nullity=int((~ok).sum()),gains_mHa2=hist,cycles=len(hist))
    return W
def audit_refit(u,w,M,passes=8,tol=1.e-6):
    info={}
    E=residual(u,w,M)
    a=np.vdot(E,E)*1.e6
    del E
    new=exact(u,w,M,passes=passes,tol=tol,stats=info)
    E=residual(u,new,M)
    b=np.vdot(E,E)*1.e6
    del E
    err=abs(a-b-sum(info['gains_mHa2']))
    assert err<1.e-4 and b<=a+1.e-6,(a,b,err)
    info.update(before_mHa=np.sqrt(a),after_mHa=np.sqrt(b),balance_mHa2=err)
    gc.collect()
    return new,info
