# SPDX-License-Identifier: Apache-2.0
# Modified #92, math and symbolic replay excerpts. See NOTICE and adapt92.py.
# Copyright 2026 V2-APEX contributors, changes #82, #85, #92
from physics import *
from scipy.optimize import minimize

step=STEP
sc=SC
support=splitmass
def tensor(u,w):
    return (w.transpose(0,2,1)@proj(u).reshape(*w.shape[:2],-1)).reshape(-1,D)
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
    def matvec(self,x,transpose):
        if os.getenv('CPU_SEARCH144') or not os.getenv('SEARCH144'):return x@self.vs if transpose else self.vs@x
        from fast144 import d,cpu
        if not hasattr(self,'gvs'):self.gvs=d(self.vs)
        return cpu(d(x)@self.gvs if transpose else self.gvs@d(x))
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
        base=self.raw.base-unpack(self.matvec(v.ravel(),True))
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
        cov=__import__('engine144').cov(f,delta) if not os.getenv('CPU_SEARCH144') and os.getenv('SEARCH144') else (f.k@delta[None]@f.k.transpose(0,1,3,2)).sum(1)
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
        dv=self.matvec(pack(w1*e+(U*eig)@U.T),False).reshape(v.shape)
        dv+=(rho-1.)*(gw@a[:,:,None])[:,:,0]
        go=gh/rho+drho*rho*o/sq.sum()+(raww.transpose(0,2,1)@dv[:,:,None])[:,:,0]
        go+=(rho-1.)*(ga-2.*a*(o*ga).sum(1,keepdims=True))/sq
        gw+=dv[:,:,None]*o[:,None,:]
        gx=(self.L.transpose(0,2,1)@gw@self.R)*self.scale
        gz=self.O.transpose(0,2,1)@go[:,:,None]
        return float(price*1.e6),np.concatenate((gx.ravel(),gz.ravel()))*1.e6
def free_one(h,q,e,stop,rounds=10):
    """Polish the free prefix only. The entire locked suffix stays bit-identical.
    Recompute the exact branch of the eigenvalue matching after each sweep.
    """
    if stop==0:return q,0
    q=q.copy()
    a=np.arange(stop);turn=np.repeat([-1,1,-2,2,-4,4],stop)
    col=np.tile(a,6);cs=np.cos(turn[:,None]*step)-1;sn=np.sin(turn[:,None]*step)
    sub=support(e);rng=np.random.default_rng(411)
    changes=0
    for _ in range(rounds):
        v=decode(q,e)
        err,_,_,vals,perm=matched(h,v)
        jac=np.zeros((N,stop,N));amp=np.zeros((N,N));amp[:,0]=1.
        c=np.cos(step*q);s=np.sin(step*q)
        for k,(i,j) in enumerate(e):
            jac[:,:,j]=jac[:,:,i]*s[:,k,None];jac[:,:,i]*=c[:,k,None]
            if k<stop:
                jac[:,k,i]=-s[:,k]*amp[:,i];jac[:,k,j]=c[:,k]*amp[:,i]
            amp[:,j]=s[:,k]*amp[:,i];amp[:,i]*=c[:,k]
        old=q.copy();before=(err**2).sum()
        for i in rng.permutation(N):
            d=cs*sub[col]*v[i]+sn*jac[i,col]
            t=vals[i]*(err-vals[i]*np.outer(v[i],v[i]))
            delta=2*(2*d@(t@v[i])+np.sum((d@t)*d,axis=1))
            new=((q[i,col].astype(int)+32)%64-32)+turn
            delta[(new< -32)|(new>31)]=np.inf
            k=delta.argmin()
            if delta[k]>=-1e-14:continue
            u=v[i]+d[k]
            err+=vals[i]*(np.outer(u,u)-np.outer(v[i],v[i]))
            q[i,col[k]]=(int(q[i,col[k]])+int(turn[k]))%128
        if np.array_equal(old,q):break
        er=matched(h,decode(q,e))[0]
        if (er**2).sum()>=before:q=old;break
        changes+=int((old!=q).sum())

    return q,changes



