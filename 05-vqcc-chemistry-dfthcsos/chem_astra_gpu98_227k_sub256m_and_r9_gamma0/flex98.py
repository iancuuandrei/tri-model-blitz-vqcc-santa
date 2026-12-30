# Astra 98. Added explicit upper two-body error penalty.
# SPDX-License-Identifier: Apache-2.0
# Astra 96. Fixed permutation optimization based on weights94.Coupled.
from weights94 import *
class Flex(Coupled):
    def evaluate(self,x,weight=4.,cut=.01950,eta=1.e-6,eps=1.e-5,output=False):
        f=self.f
        raww,o=self.decode(x)
        v=(raww@o[:,:,None])[:,:,0]
        base=self.raw.base-unpack(v.ravel()@self.vs)
        e,ev,U,vals,perm=matched(base,self.one)
        real1=np.linalg.norm(e)
        if not np.array_equal(perm,self.keep):
            self.switches+=1
            perm=self.keep
            e=(self.one.T*ev[perm])@self.one-base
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
        norm=np.sqrt(AIM*(2*(np.abs(ev).sum()+dm.lambda_h2(wh,oh))-AIM))
        self.last=real1,np.sqrt(e2sq),norm
        e2=np.sqrt(e2sq)
        extra=max(0.,e2-self.cap)
        gw=((f.lin+cov)@wh)*(1+2*self.strength*extra/e2)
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
        price=.25*e2sq+.5*self.strength*extra**2+.5*weight*excess**2+eta*(lam_smooth-283.)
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

