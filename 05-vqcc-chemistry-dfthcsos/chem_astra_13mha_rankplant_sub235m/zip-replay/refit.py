# SPDX-License-Identifier: Apache-2.0
"""Reduced fixed-chart refit with spectral price and explicit absorbed-H1 anchors."""
from fit import gpu,cpu,t,train,asvec
from measure import *
from chains import *
from onebody import polish

def identity(a,g0,y,w,anchor=None,mu=0.,iters=125,c=.007,init=None):
    # Convex in offsets at fixed W, using a smooth approximation to the
    # nuclear norm. Penalize the two nonconstant terms of 2*Lambda - gap.
    l1=np.abs(w).sum(1).ravel()
    s=w.sum(1).ravel()
    def f(o):
        v=o@y
        d,U=np.linalg.eigh(a-unpack(v))
        ab=np.hypot(d,width)
        B=np.hypot(o+s,width)
        gap=g0+.5*o@o+(ab-d).sum()
        slack=(ab+d).sum()+.5*((l1+B)**2-o**2).sum()
        g=o-y@pack((U*((1+c)*d/ab+c-1))@U.T)+c*((l1+B)*(s+o)/B-o)
        val=gap+c*slack
        if anchor is not None:
            err=v-anchor
            val+=mu*(err@err)
            g+=2*mu*(y@err)
        return float(val),g
    o=-1.48*s if init is None else init.ravel()
    for width,num in [(.001,max(15,iters//3)),(1.e-5,iters)]:
        res=minimize(f,o,method='L-BFGS-B',jac=True,options=dict(ftol=5.e-14,maxiter=num,maxcor=14,gtol=1.e-10))
        o=res.x
    return o.reshape(w.shape[0],w.shape[2])

def calibrate(a,g0,v,y,w,o,target=3.91501):
    """Minimum Frobenius change in a rank-one scaling per group, preserving oX.
    Uniform scaling is a fallback. For each block, scale W along o and apply
    the inverse to o. The Gram change is (s_r^2 - 1) v_r v_r^T/||o_r||².
    """
    r,b,c=w.shape
    d=np.linalg.eigvalsh(a-unpack(o.ravel()@y))
    K=g0+np.sum(abs(d)-d)
    den=target-K
    if den<=0:return w,o,1.
    sq=(o*o).sum(1)
    e0=y.T@y-v
    q=o/np.sqrt(sq)[:,None]
    x=(q[:,None]@y.reshape(r,c,-1))[:,0]
    gram=(x@x.T)**2
    grad=np.sum((x@e0)*x,axis=1)
    def score(d):return d@(gram@d+2*grad)
    uniform=.5*sq.sum()/den-1
    best=uniform*np.ones(r)
    for _ in range(6):
        normal=.5*sq/(1+best)**2
        kkt=np.block([[gram,normal[:,None]],[normal[None,:],np.zeros((1,1))]])
        rhs=np.r_[-grad,normal@best+.5*(sq/(1+best)).sum()-den]
        candidate=np.linalg.lstsq(kkt,rhs,rcond=1.e-12)[0][:-1]
        if candidate.min()<=-.95:break
        candidate=(1+candidate)*(.5*(sq/(1+candidate)).sum()/den)-1
        if score(candidate)>score(best)+1.e-15:break
        best=candidate
    scale=np.sqrt(1+best)
    wp=w+((w@q[...,None])*q[:,None,:])*(scale-1)[:,None,None]
    op=o/scale[:,None]
    if np.linalg.norm((1+uniform)*(y.T@y)-v)**2<np.sum(e0**2)+score(best):
        scale=np.sqrt(1+uniform)
        wp,op=w*scale,o/scale
    return wp,op,float(abs(scale-1).max() if np.ndim(scale) else abs(scale-1))

class Fixed:
    """Exact quartic in the block coefficient Grams, recentered in fp64."""
    def __init__(self,v,u,w,o,anchor,mu=0.00006,price=8.e-7):
        r,b,c=w.shape
        self.shape=w.shape
        self.mu=mu
        self.price=price
        p=(u[:,:,i]*u[:,:,j]*fac).reshape(r*b,-1)
        y=makeY(u,w)
        E=y.T@y-v
        self.err0=gpu(np.sum(E*E))
        p3=p.reshape(r,b,-1)
        self.e0=gpu((p@E).reshape(r,b,-1)@p3.transpose(0,2,1))
        self.gram=gpu((p@p.T).reshape(r,b,r,b).transpose(0,2,1,3).copy())
        self.S0=gpu(w@w.transpose(0,2,1))
        self.P=gpu(p)
        self.o=gpu(o)
        self.anchor=gpu(anchor)
    def value_grad(self,x):
        r,b,c=self.shape
        w=x.view(self.shape)
        d=w@w.mT-self.S0
        # Apply block Hessian to d. Blocks are symmetric by construction.
        h=((self.gram@d.unsqueeze(0))@self.gram.mT).sum(1)
        e=self.err0+(d*(2*self.e0+h)).sum()
        g=(self.e0+h)@w
        z=(w@self.o.unsqueeze(-1)).flatten()
        diff=z@self.P-self.anchor
        g=g+self.mu*(self.P@diff).view(r,b,1)*self.o.unsqueeze(1)
        a=(w.square()+1.e-11).sqrt()
        s=w.sum(1)+self.o
        d0=(s.square()+1.e-11).sqrt()
        tot=a.sum(1)+d0
        penalty=.25*self.price*(tot.square()-self.o.square()).sum()
        g=g+.5*self.price*tot[:,None,:]*(w/a+(s/d0)[:,None,:])
        return .25*e+.5*self.mu*diff.square().sum()+penalty,g.flatten(),e.clamp_min(0)
    def pre(self,x,eps):
        r,b,c=self.shape
        w=x.view(self.shape)
        p=self.gram.diagonal(dim1=0,dim2=1).permute(2,0,1)
        C=w.mT@p@w+self.mu*self.o[:,:,None]*self.o[:,None,:]
        return (t.linalg.inv(p+(.01+eps)*t.eye(b,device=x.device)),
                t.linalg.inv(C+eps*t.eye(c,device=x.device)))
    def h0(self,g,pre):
        p,q=pre
        return (p@g.view(self.shape)@q).flatten()

def refit(v,a,g0,z,w,anchor,it=280,price=8.e-7):
    r,b,c=w.shape
    u=from_words(z[76:],7).reshape(r,b,76)
    y=makeY(u,w)
    o=identity(a,g0,y,w,anchor,.06,60)
    start=float(np.linalg.norm(v-y.T@y))
    print('  refit starts at',start,'shape',w.shape,flush=True)
    for mu in [0.00005,0.0005]:
        f=Fixed(v,u,w,o,anchor,mu,price)
        x=train(f,gpu(w).flatten().clone(),steps=it,hist=9,eps=.0005,report=it,update=it)
        w=cpu(x).reshape(r,b,c).astype(float)
        y=makeY(u,w)
        o=identity(a,g0,y,w,anchor,mu*80,65)
        del f
    before=measure(a,g0,y,w,o,from_words(z[:76],7),np.linalg.norm(v-y.T@y))
    wt,ot,scale=calibrate(a,g0,v,y,w,o)
    yt=makeY(u,wt)
    drift=float(np.linalg.norm(ot.ravel()@yt-o.ravel()@y))
    tol=float(np.linalg.norm(ot.ravel()@yt-anchor))
    assert drift<1.e-9,drift
    after=measure(a,g0,yt,wt,ot,from_words(z[:76],7),np.linalg.norm(v-yt.T@yt))
    return wt,ot,dict(initial_e2_mHa=1000*start,pre_calibration=before,calibrated=after,
                      max_scale_change=scale,anchor_residual_Ha=tol,calibration_drift_Ha=drift)

def fitted(v,a,g0,u,w,b=7,polish_iters=12):
    y=makeY(u,w)
    o=identity(a,g0,y,w)
    w,o,scale=calibrate(a,g0,v,y,w,o)
    y=makeY(u,w)
    anchor=o.ravel()@y
    h=a-unpack(anchor)
    d,E=np.linalg.eigh(h)
    first=np.rint(signed(E.T,b)).astype(int)%(1<<b)
    if polish_iters:first,_=polish(h,first,b,steps=polish_iters)
    row=from_words(first,b)
    met=measure(a,g0,y,w,o,row,np.linalg.norm(y.T@y-v))
    return w,o,anchor,row,d,met

def save_submission(name,z,b,w,o):
    folder=Path(name)
    folder.mkdir(exist_ok=True)
    u=from_words(z[76:],b).reshape(w.shape[0],w.shape[1],76)
    np.savez(folder/'submission.npz',U=u,W=w,H2_I=o+w.sum(1),tree_edges=edges,
             angle_words=z,brot=np.asarray(b),**ref.load_fixed_shifts())
