# SPDX-License-Identifier: Apache-2.0
"""Matrix-free global Gauss-Newton in Givens angles (radians) and w.

M is a symmetric target in the isometric packed lower-triangle basis.
The residual is X.T @ X - M. No Jacobian or global normal is formed.
Provide float64 tensors on the same device, and a host tree.
"""
import torch
from shared_residue import validate

def pack(A):
    i,j=torch.tril_indices(A.size(-1),A.size(-1),device=A.device)
    return A[...,i,j]*torch.where(i==j,1.,2.).to(A).sqrt()

def _dot(x,y):
    return sum((a*b).sum() for a,b in zip(x,y))

def _add(x,y,s=1.):
    return tuple(a+s*b for a,b in zip(x,y))

class StageLM:
    def __init__(self,M,edges,theta,w,frozen=None,damping=1e-4):
        self.edges=validate(edges).tolist()
        n=len(edges)+1
        if M.shape!=(n*(n+1)//2,)*2 or w.ndim!=3 or theta.shape!=(*w.shape[:2],n-1):
            raise ValueError('incompatible packed M, angles or weights')
        if any(t.device!=M.device or t.dtype!=M.dtype for t in (w,theta)):
            raise ValueError('dtype and device must match')
        if damping<=0:raise ValueError('positive damping required')
        self.theta=theta.detach().clone()
        self.w=w.detach().clone()
        self.M=M.detach()
        self.damping=damping
        self.i,self.j=torch.tril_indices(n,n,device=w.device)
        self.s=torch.where(self.i==self.j,1.,2.).to(w).sqrt()
        self.set_mask(frozen)
        self.refresh()

    def set_mask(self,frozen=None):
        self.frozen=(torch.zeros_like(self.theta,dtype=torch.bool) if frozen is None else
                     torch.broadcast_to(torch.as_tensor(frozen,device=self.theta.device,
                                                      dtype=torch.bool),self.theta.shape).clone())

    def forward(self,theta):
        cs,sn=theta.cos(),theta.sin()
        u=theta.new_empty((*theta.shape[:2],theta.size(-1)+1))
        u[...,0]=1.
        incoming=torch.empty_like(theta)
        for k,(p,c) in enumerate(self.edges):
            incoming[...,k]=u[...,p]
            u[...,c]=u[...,p]*sn[...,k]
            u[...,p]*=cs[...,k]
        return u,cs,sn,incoming

    def projectors(self,u):
        return u[...,self.i]*u[...,self.j]*self.s

    def factors(self,P,w):
        return (w.mT@P).flatten(0,1)

    def residual(self,theta,w):
        P=self.projectors(self.forward(theta)[0])
        x=self.factors(P,w)
        return torch.addmm(self.M,x.T,x,beta=-1.)

    def refresh(self):
        self.u,self.cs,self.sn,self.a=self.forward(self.theta)
        self.P=self.projectors(self.u)
        self.X=self.factors(self.P,self.w)
        self.E=torch.addmm(self.M,self.X.T,self.X,beta=-1.)

    def du(self,dt):
        dt=dt.masked_fill(self.frozen,0)
        v=torch.zeros_like(self.u)
        a=self.a*dt
        for k,(p,c) in enumerate(self.edges):
            v[...,c]=v[...,p]*self.sn[...,k]+a[...,k]*self.cs[...,k]
            v[...,p]=v[...,p]*self.cs[...,k]-a[...,k]*self.sn[...,k]
        return v

    def jvp(self,dt,dw):
        v=self.du(dt)
        i,j=self.i,self.j
        dP=(v[...,i]*self.u[...,j]+self.u[...,i]*v[...,j])*self.s
        dX=self.factors(dP,self.w)+self.factors(self.P,dw)
        Y=self.X.T@dX
        return Y+Y.T

    def vjp(self,Y):
        gX=(self.X@(Y+Y.T)).reshape(self.w.size(0),self.w.size(2),-1)
        gw=self.P@gX.mT
        gp=(self.w@gX)*self.s
        v=torch.zeros_like(self.u)
        i,j=self.i,self.j
        v.index_add_(2,i,gp*self.u[...,j])
        v.index_add_(2,j,gp*self.u[...,i])
        gt=torch.empty_like(self.theta)
        for k in reversed(range(len(self.edges))):
            p,c=self.edges[k]
            cs,sn=self.cs[...,k],self.sn[...,k]
            gt[...,k]=self.a[...,k]*(cs*v[...,c]-sn*v[...,p])
            v[...,p]=cs*v[...,p]+sn*v[...,c]
        return gt.masked_fill(self.frozen,0),gw

    def preconditioner(self):
        # Exact diagonal C-by-C weight blocks, shared inverse plus
        # Sherman-Morrison rank-one correction, and tangent scale.
        x=self.X.reshape(self.w.size(0),self.w.size(2),-1)
        gram=x@x.mT
        A=2*gram+self.damping*torch.eye(x.size(1),device=x.device,dtype=x.dtype)
        L=torch.linalg.cholesky(A)
        z=self.P@x.mT
        invz=torch.cholesky_solve(z.mT,L).mT
        denom=0.5+(invz*z).sum(-1,True)
        d=4*((self.w@gram)*self.w).sum(-1,True)*self.a.square()+self.damping
        def apply(pair):
            t,w=pair
            y=torch.cholesky_solve(w.mT,L).mT
            return t/d,y-invz*((y*z).sum(-1,True)/denom)
        return apply

    @torch.no_grad()
    def step(self,cg=12,tol=1.e-4):
        pre=self.preconditioner()
        g=self.vjp(self.E)
        r=tuple(-x for x in g)
        p=pre(r)
        z=tuple(torch.zeros_like(x) for x in g)
        rz=_dot(r,p)
        first=rz.clone()
        used=0
        for _ in range(cg):
            if rz<=tol*tol*first or rz<=0:break
            Hp=_add(self.vjp(self.jvp(*p)),p,self.damping)
            alpha=rz/_dot(p,Hp)
            z=_add(z,p,alpha)
            r=_add(r,Hp,-alpha)
            y=pre(r)
            new=_dot(r,y)
            p=_add(y,p,new/rz)
            rz=new
            used+=1
        pred=-_dot(g,z)-.5*self.jvp(*z).square().sum()
        t,w=_add((self.theta,self.w),z)
        old=.5*self.E.square().sum()
        new=.5*self.residual(t,w).square().sum()
        rho=float((old-new)/pred) if pred>0 else -1.
        accepted=rho>1.e-4 and bool(new<old)
        if accepted:
            self.theta,self.w=t,w
            self.refresh()
        self.damping=max(1e-12,min(1e8,self.damping*(.4 if rho>.75 else (4. if rho<.25 else 1.))))
        return dict(cost=float(new if accepted else old),rho=rho,accepted=accepted,
                    damping=self.damping,cg_iterations=used)

    @torch.no_grad()
    def whiten(self,ridge=1e-12):
        """Sequential PSD rank-C covariance fit in each group's span.
        Align the copy gauge to old weights. Accept only real cost descent.
        """
        accepted=0
        r,b,c=self.w.shape
        for g in range(r):
            P=self.P[g]
            x=self.X[g*c:(g+1)*c]
            L=torch.linalg.cholesky(P@P.T+ridge*torch.eye(b,dtype=P.dtype,device=P.device))
            Q=torch.linalg.solve_triangular(L,P,upper=False)
            old=Q@x.T
            A=old@old.T-(Q@self.E)@Q.T
            ev,V=torch.linalg.eigh((A+A.T)*.5)
            W=V[:,-c:]*ev[-c:].clamp_min(0).sqrt()
            W=torch.linalg.solve_triangular(L.T,W,upper=True)
            if c>b:
                W=torch.cat((W,W.new_zeros((b,c-b))),1)
            U,_,Vt=torch.linalg.svd(W.T@self.w[g],full_matrices=False)
            W=W@(U@Vt)
            y=W.T@P
            delta=y.T@y-x.T@x
            if (self.E*delta).sum()+.5*delta.square().sum()<0:
                self.w[g]=W
                x.copy_(y)
                self.E.add_(delta)
                accepted+=1
        return accepted
