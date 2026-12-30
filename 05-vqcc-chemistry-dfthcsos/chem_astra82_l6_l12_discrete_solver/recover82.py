# SPDX-License-Identifier: Apache-2.0
# Modified #78 physics.FixedGap and coupled.Coupled excerpts for #82 CPU recovery.
# Copyright 2026 V2-APEX contributors
from refit82 import *
SC=sc
class FixedGap:
    """Exact Gram contraction with the residual anchored in FP64."""
    def __init__(self,z,mat):
        self.w0=w=z["W"]
        self.o=z["H2_I"]-w.sum(1)
        self.r,self.b,c=w.shape
        self.u=z["U"].reshape(-1,N)
        p=self.u[:,I]*self.u[:,J]*SC
        y=(w.transpose(0,2,1)@p.reshape(self.r,self.b,-1)).reshape(-1,len(I))
        e=y.T@y-mat
        self.e02=np.vdot(e,e)
        self.k=(p@p.T).reshape(self.r,self.b,self.r,self.b).transpose(0,2,1,3).copy()
        p=p.reshape(self.r,self.b,-1)
        self.lin=(p@e)@p.transpose(0,2,1)
        self.g0=w@w.transpose(0,2,1)
        # Orthogonal right complement of the physical offsets.
class Coupled:
    def __init__(self,raw,z):
        self.raw=raw
        self.f=f=FixedGap(z,raw.M)
        self.w0=f.w0
        self.o=f.o
        self.r,self.b,self.c=self.w0.shape
        self.vs=proj(f.u)
        self.one=decode(z['angle_words'][:76],z['tree_edges'])
        self.p1=proj(self.one)
        self.grid=z['angle_words']
        self.ker=f.k[np.arange(self.r),np.arange(self.r)]
        self.K=self.w0.transpose(0,2,1)@self.ker@self.w0
        self.z=z
        self.x0=np.zeros(self.w0.size+self.o.size)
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
        cov=(f.k@delta[None]@f.k.transpose(0,1,3,2)).sum(1)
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


def recover(x,q,w,o,its=150,sweeps=5,frac=.015,eta=1.8e-6,cut=.01945):
    # The unrestricted block optima can incur a large L1 tax. Dampen each
    # aggregate sweep towards the incoming weights before the constrained fit.
    u=decode(q[N:],x.e)
    psd=exact_refit(u,w,x.M,sweeps)
    wf=w+frac*(psd-w)
    z=dict(U=u,W=wf,H2_I=o+wf.sum(1),tree_edges=x.e,angle_words=q)
    model=Coupled(x,z)
    model.metric(1.6,.0004)
    start=model.x0
    fun=lambda v:model.evaluate(v,1.6,cut,eta,8.e-6)
    opt=minimize(fun,start,jac=True,method='L-BFGS-B',options=dict(maxiter=its,maxls=24,maxcor=14,ftol=1.e-14,gtol=1.e-9))
    w1,o1,_=model.evaluate(opt.x,output=True)
    wt,ot=rotate(w1,o1,iters=140)
    return wt,ot,dict(iterations=opt.nit,evaluations=opt.nfev,stop=str(opt.message),sweeps=sweeps,frac=frac,
                    psd_shift=np.linalg.norm(psd-w),eta=eta,cut=cut,delta_o=np.linalg.norm(o1-o))

