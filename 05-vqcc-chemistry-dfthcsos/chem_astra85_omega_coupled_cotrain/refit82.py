# SPDX-License-Identifier: Apache-2.0
# Modified #78 physics/offset_fit and #80 cartesian excerpts for #82 CPU use.
# Copyright 2026 V2-APEX contributors
from common import *
from one80 import matched,unpack,density
from scipy.optimize import minimize
AIM=3.914912
def proj(u):return u[...,I]*u[...,J]*sc
def gap_retract(raw,y,w,o):
    """Scale the offset-parallel part of each group. H and one-body
    matching remain invariant. Re-evaluate the exact physical errors after."""
    val=np.linalg.eigvalsh(raw.base-unpack(o.ravel()@y))
    rest=raw.g0+abs(val).sum()-val.sum()
    if rest>=AIM:
        return w,o
    ratio=math.sqrt(.5*np.vdot(o,o)/(AIM-rest))
    e=unit(o)
    dw=(w@e[:,:,None])*e[:,None,:]
    return w+(ratio-1)*dw,o/ratio

def rotate(w,o,iters=100):
    """Cayley retraction in copy space preserves the entire (W,o) Gram."""
    c=w.shape[-1]
    eye=np.eye(c)
    x=np.concatenate([w,-(w.sum(1)+o)[:,None,:]],axis=1)
    def val(a):
        return .5*np.sum(abs(a).sum(1)**2,axis=1)
    f=val(x)
    speed=np.full(len(w),.0005)
    rotation=np.broadcast_to(eye,(len(w),c,c)).copy()
    for k in range(iters):
        a=np.hypot(x,1.e-5 if k<iters//2 else 1.e-7)
        g=x/a*a.sum(1,keepdims=True)
        s=x.transpose(0,2,1)@g
        tangent=.5*(s-s.transpose(0,2,1))*speed[:,None,None]
        step=np.linalg.solve(eye+tangent,eye-tangent)
        trial=x@step
        got=val(trial)
        use=got<f-1.e-13
        x[use]=trial[use]
        rotation[use]=rotation[use]@step[use]
        f[use]=got[use]
        speed=np.clip(np.where(use,1.35*speed,.5*speed),1e-14,.03)
        if speed.max()<1.e-13:
            break
    assert np.max(abs(rotation.transpose(0,2,1)@rotation-eye))<2.e-11
    return w@rotation,(o[:,None,:]@rotation)[:,0]

def exact_refit(u,w,M,sweeps=2):
    """For each rho solve min ||R-P^T W W^T P||_F over rank <= C, PSD, exactly on span(P)."""
    r,b,c=w.shape;w=w.copy();us=u.reshape(r,b,N)
    K=(u@u.T)**2;K=K.reshape(r,b,r,b).transpose(0,2,1,3)
    P=(us[:,:,I]*us[:,:,J]*sc).copy(order='C')
    proj=(P.reshape(-1,len(I))@M).reshape(P.shape)@P.transpose(0,2,1)
    del P
    for _ in range(sweeps):
        for h in range(r):
            a,V=np.linalg.eigh(K[h,h]);live=a>max(a)*1.e-11
            B=V[:,live]/np.sqrt(a[live])
            cross=K[h]@w;cross[h]=0
            X=cross.transpose(1,0,2).reshape(b,-1)
            L=B.T@(proj[h]-X@X.T)@B
            d,Z=np.linalg.eigh(.5*(L+L.T))
            new=B@(Z[:,-c:]*np.sqrt(d[-c:].clip(0)))
            if new.shape[1]<c:new=np.pad(new,((0,0),(0,c-new.shape[1])))
            # Orthogonal alignment to the old copy frame, invariant to physical error.
            l,_,rt=np.linalg.svd(new.T@K[h,h]@w[h])
            w[h]=new@(l@rt)
    return w

def target(raw,y,w,o,rows,cap,cut=.0196,mu=0.005):
    """Use H=B-Z.Y as the local coordinate and the eigensystem's exact derivative.
    Positive spectral mass controls the attainable lambda at fixed gap.
    The offset-dependent weight retraction is done only after this solve.
    """
    z=o.ravel()
    er,ev,v,vals,perm=matched(raw.base-unpack(z@y),rows)
    tax=dm.lambda_h2(w,o)-.25*(z@z)
    maxpos=cap**2/AIM+raw.g0-2*tax
    Q=y@y.T
    d,R=np.linalg.eigh(Q)
    L=R/np.sqrt(np.maximum(0,d)+mu)
    ly=L.T@y
    base=raw.base-unpack(z@y)
    p=proj(rows)
    def fg(x):
        u=z+L@x
        h=base-unpack(x@ly)
        e,ev,v,vals,perm=matched(h,rows)
        e1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=p@pack(e)
        grad=ly@pack(e-(v*adj)@v.T)/max(e1,1.e-12)
        sign=np.clip(ev*1.e5,-1.,1.)
        pos=2*ev.clip(min=0).sum()
        slope=-ly@pack((v*(1.+sign))@v.T)
        gap=raw.g0+abs(ev).sum()-ev.sum()+.5*(u@u)
        gdiff=L.T@u-ly@pack((v*(sign-1.))@v.T)
        a=max(e1-cut,0.)
        b=max(pos-maxpos,0.)
        c=gap-AIM
        # The true chemistry and the full L1 normalization are recomputed
        # on the integer table independently, outside this surrogate.
        f=.5*(1.e6*a*a+1.e3*b*b+60.*c*c+x@x)
        return f,1.e6*a*grad+1.e3*b*slope+60.*c*gdiff+x
    opt=minimize(fg,np.zeros(len(z)),jac=True,method='L-BFGS-B',
         options=dict(maxiter=340,ftol=1.e-13,gtol=1.e-9,maxcor=14,maxls=40))
    zz=(z+L@opt.x).reshape(o.shape)
    wf,of=gap_retract(raw,y,w,zz)
    return wf,of,dict(n=opt.nit,evals=opt.nfev,merit=opt.fun,delta_o=np.linalg.norm(zz-o),delta_w=np.linalg.norm(wf-w))

