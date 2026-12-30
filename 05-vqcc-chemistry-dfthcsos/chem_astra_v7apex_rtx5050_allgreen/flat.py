# SPDX-License-Identifier: Apache-2.0
# Adapted from the V2-APEX full and anchored gradients by V5-APEX contributors.
"""Majorization by a tangent of the concave tree cost with full W derivatives.

For h_it=||a_i||² sum_{j under t} u_ij², the tangent of
gamma sum h + eta sum p(4h) is sum d_ij ||a_i||² u_ij² + constant.
We freeze d only for the current L-BFGS block. The carrier a depends on
both W and the orbitals, so both adjoints receive the additional term.
"""
from apex import Engine,gpu,t,F32,F64,D,N,BETA,np,tensor
from geometry import sample_price,row_mass,splitmass

class Tangent(Engine):
    def fit(self,u,w,blocks=8,steps=250,eta=3.0e-5,base=4.0e-8):
        branches=splitmass(self.edges)
        if not hasattr(self,"depthcost"): self.depthcost=t.empty_like(self.u0)
        self.setmode(False)
        for block in range(blocks):
            h=row_mass(u,w)[:,None]*(u*u@branches.T)
            power=(4*h/2.6e-8)**.385
            marginal=(1+.615*power)/(1+power)**2
            coeff=(base+4*eta*marginal)@branches
            self.depthcost.copy_(gpu(coeff))
            u,w,n=self.solve(u,w,steps,"tangent",gamma=1.,check=self.accepted==0)
            assert n==steps
            z=row_mass(u,w)[:,None]*(u*u@branches.T)
            y=tensor(u,w,self.tie)
            err=1000*np.linalg.norm(y.T@y-self.raw.M)
            self.log("tangent",base=base,eta=eta,block=block+1,steps=n,e_c_mHa=err,
                     price=sample_price(4*z).sum(),flat=z.sum(),max_gradient_drift=self.drift)
        return u,w

    def full(self,x):
        u,w,y,e=self.exact(x)
        a=(w@y.view(self.r,self.c,D)).view(-1,D)
        assert self.private and not self.mode and not self.cone
        flat=t.dot((a*a).sum(1),(u*u*self.depthcost).sum(1))
        ell=(w*w+1e-8).sqrt().sum(1)
        tax=.5*(ell.square()-w.sum(1).square()).sum()
        err=e.square().sum()
        f=.25*err+self.gamma*flat+self.beta*tax+(self.hinge*w).sum()+self.offset
        return float(f),float(err.sqrt()*1000)

    def fg(self):
        th,q=self.split(self.trial)
        w=q.square() if self.cone else q
        if self.mode:
            u,amp,cs,sn=self.chart(th)
        else:
            u=th
            amp=t.ones_like(u)
        wf=w.float()
        p=t.empty((self.r,self.tie.shape[1],D),device="cuda",dtype=F32)
        dp=t.empty_like(p)
        self.native("products",((D+255)//256,self.physical),(256,1),
                    u,self.u0,self.ties,self.ij,p,dp,self.physical)
        # delta Y = delta W' P + W0' delta P. Each difference is formed
        # before rounding, avoiding subtraction of two rounded dot products.
        dy=t.baddbmm((w-self.w0).float().mT@p,self.w0.float().mT,dp).view(self.k,D)
        x=dy.T@(self.y0+.5*dy)
        e=t.empty_like(x)
        s=(D+31)//32
        blocks=t.empty(s*s,device="cuda",dtype=F64)
        self.native("anchor_residual",(s,s),(32,8),self.e0,x,e,blocks)
        err=blocks.sum()
        y=self.y0+dy
        gy=(y@e).view(self.r,self.c,D)
        yy=y.view(self.r,self.c,D)
        a=self.scatter(wf@yy)
        mu=(a*a).sum(1,dtype=F64)
        if not self.mode:
            mass=(u*u*self.depthcost).sum(1)
            ga=self.gather(a*(2*self.gamma*mass[:,None]).float())
            gy=t.baddbmm(gy,wf.mT,ga)
            gw=t.baddbmm(ga@yy.mT,p,gy.mT).double()
            flat=t.dot(mu,mass)
        else:
            gw=(p@gy.mT).double()
            flat=t.zeros_like(err)
        gz=wf@gy
        gu=t.empty_like(u)
        self.native("pull",(self.n,N),(32,1),u,gz,self.sym,self.rev,gu,self.n)
        if self.mode:
            g=t.empty_like(th)
            self.native("chart_pull",(self.n,1),(96,1),gu,self.ed,self.levels,amp,cs,sn,g,self.depth)
            g*=self.free
        else:
            gu+=2*self.gamma*mu[:,None]*self.depthcost*u
            g=gu-u*(u*gu).sum(1,keepdim=True)
        aabs=(w*w+1.e-8).sqrt()
        ell,sg=aabs.sum(1),w.sum(1)
        tax=.5*(ell.square()-sg.square()).sum()
        gw+=self.beta*(ell[:,None,:]*(w/aabs)-sg[:,None,:])+self.hinge
        if self.cone:
            gw*=2*q
        f=.25*err+self.beta*tax+self.gamma*flat+(self.hinge*w).sum()+self.offset
        info=t.stack([f,1000*err.sqrt(),(dy*dy).sum(dtype=F64),flat,tax])
        return info,self.join(g,gw),mu[:,None]*amp.square()

