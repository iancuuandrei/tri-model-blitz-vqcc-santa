# Modified for #113 portable execution. SPDX-License-Identifier: Apache-2.0
# Adapted by #106 from #101 physics, weights94, fit96, with local imports and no extra readers.
# Modified 2026 by V7-APEX contributors.
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 V2-APEX contributors
# V4-APEX numerical kernels through Astra72, adapted by V5 for raw CPU replay.
# Reduced to CPU kernels in #161. Rotation from #149 lambda_floor_polish.
import numpy as np
from scipy.optimize import minimize,linear_sum_assignment
from dfthcsos.scoreinfra import dfthc_math as dm
import scipy.linalg as la
N=76; I,J=np.tril_indices(N); D=len(I); SC=np.sqrt(1.+(I!=J))
STEP=np.pi/64; AIM=3.914912; BETA=1.e-5
# From apex.py
def pack(h):
    return h[...,I,J]*SC

def unpack(z):
    h = np.empty(z.shape[:-1]+(N,N))
    h[...,I,J] = h[...,J,I] = z/SC
    return h

def proj(u):
    return u[...,I]*u[...,J]*SC

def matched(h,rows):
    ev,v=np.linalg.eigh(h)
    i,j=linear_sum_assignment(-np.abs(rows@v))
    vals=np.empty_like(ev)
    vals[i]=ev[j]
    err=(rows.T*vals)@rows-h
    return err,ev,v,vals,j

class Coupled:
    def metric(self,alpha,damp):
        ev,L=np.linalg.eigh(self.ker)
        # Approximate smooth curvature of the eigenvalue reconstruction and W^T P.
        sp,R=np.linalg.eigh(self.K+alpha*self.o[:,:,None]*self.o[:,None,:])
        self.L=L
        self.R=R
        self.scale=1./np.sqrt(np.maximum(0,ev[:,:,None])*np.maximum(0,sp[:,None,:])+damp)
        g,V=np.linalg.eigh(self.K)
        self.O=V/np.sqrt(alpha*np.maximum(0,g[:,None,:])+.003)
    def decode(self,x):
        dx=x[:self.w0.size].reshape(self.w0.shape)
        raww=self.w0+self.L@(dx*self.scale)@self.R.transpose(0,2,1)
        o=self.o+(self.O@x[self.w0.size:].reshape(self.r,self.c,1))[:,:,0]
        return raww,o
    def evaluate(self,x,weight=4.,cut=.01950,eta=1.e-6,eps=1.e-5,output=False):
        f=self.f
        raww,o=self.decode(x)
        v=(raww@o[:,:,None])[:,:,0]
        base=self.raw.base-unpack(v.ravel()@self.vs)
        e,ev,U,vals,perm=matched(base,self.one)
        err1=np.linalg.norm(e)
        adj=np.empty_like(ev)
        adj[perm]=self.p1@pack(e)
        sign=np.sign(ev)
        rem=AIM-self.raw.g0-abs(ev).sum()+ev.sum()
        if rem<10:return 1.e20,np.zeros_like(x)
        sq=(o*o).sum(axis=1,keepdims=True)
        a=o/sq
        rho=np.sqrt(.5*sq.sum()/rem)
        wh=raww+(rho-1.)*v[:,:,None]*a[:,None,:]
        oh=o/rho
        delta=wh@wh.transpose(0,2,1)-f.g0
        cov=self.cov_gpu(delta) if hasattr(self,"cov_gpu") else (f.k@delta[None]@f.k.transpose(0,1,3,2)).sum(1)
        e2sq=f.e02+np.sum((2*f.lin+cov)*delta)
        gw=(f.lin+cov)@wh
        if output:return wh,oh,dict(e1=err1*1000,e2=np.sqrt(e2sq)*1000,rho=rho,
                          lam=np.sqrt(AIM*(2*(np.abs(ev).sum()+dm.lambda_h2(wh,oh))-AIM)))
        absw=np.hypot(wh,eps)
        b=wh.sum(1)+oh
        ab=np.hypot(b,eps)
        m=absw.sum(1)+ab
        gh=.5*eta*m*b/ab
        gw+=.5*eta*m[:,None,:]*(wh/absw)+gh[:,None,:]
        lam_smooth=np.abs(ev).sum()+.25*np.sum(m*m)
        excess=max(0.,err1-cut)
        price=.25*e2sq+.5*weight*excess**2+eta*(lam_smooth-283.)
        ga=(gw.transpose(0,2,1)@v[:,:,None])[:,:,0]
        drho=np.sum(ga*a)-np.sum(gh*o)/rho**2
        w1=weight*excess/max(err1,1.e-14)
        # d rho / d g_spectral = rho/(2 rem). d g_spectral / d v = -P(sign-1).
        eig=-w1*adj-eta*sign-drho*rho/(2*rem)*(sign-1.)
        dv=(self.vs@pack(w1*e+(U*eig)@U.T)).reshape(v.shape)
        dv+=(rho-1.)*(gw@a[:,:,None])[:,:,0]
        go=gh/rho+drho*rho*o/sq.sum()+(raww.transpose(0,2,1)@dv[:,:,None])[:,:,0]
        go+=(rho-1.)*(ga-2.*a*(o*ga).sum(1,keepdims=True))/sq
        gw+=dv[:,:,None]*o[:,None,:]
        gx=(self.L.transpose(0,2,1)@gw@self.R)*self.scale
        gz=self.O.transpose(0,2,1)@go[:,:,None]
        return float(price*1.e6),np.concatenate((gx.ravel(),gz.ravel()))*1.e6

def rotate(w,o,n=150):
    """Minimize the column 1-norm penalty on products of orthogonal groups.
    Cayley charts are recentered as smoothing decreases. Retain the best
    exact nonsmoothed value per block, even if the smooth endpoint is worse.
    """
    x=np.concatenate((w,(o+w.sum(1))[:,None]),axis=1)
    c=w.shape[-1]
    eye=np.eye(c)
    def energy(x):return np.sum(abs(x).sum(1)**2,axis=1)
    for eps in (3.e-5,1.e-6,4.e-8,1.e-9):
        best=x.copy()
        value=energy(x)
        def fun(z):
            a=z.reshape(len(x),c,c)
            inv=np.linalg.inv(eye+a-a.swapaxes(1,2))
            p=x@inv
            b=2*p-x
            val=energy(b)
            ok=val<value
            best[ok]=b[ok];value[ok]=val[ok]
            t=np.sqrt(b*b+eps**2)
            norm=t.sum(1)
            g=-4*p.swapaxes(1,2)@(norm[:,None]*b/t)@inv.swapaxes(1,2)
            return np.sum(norm**2),(g-g.swapaxes(1,2)).ravel()
        minimize(fun,np.zeros(len(x)*c*c),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=n,ftol=1.e-15,gtol=1.e-10,maxcor=10))
        x=best
    return x[:,:-1],x[:,-1]-x[:,:-1].sum(1)
AIM=3.91490401
