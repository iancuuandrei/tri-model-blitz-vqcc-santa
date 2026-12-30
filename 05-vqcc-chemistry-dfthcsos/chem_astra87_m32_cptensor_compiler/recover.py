# SPDX-License-Identifier: Apache-2.0
"""Bounded coupled W and offset optimization with fixed integer angle words.

The objective uses exact packed symmetric Gram contractions. Final metrics
always come from the separate unmodified official evaluator.
"""
import numpy as np
from scipy.optimize import minimize,linear_sum_assignment
I,J=np.tril_indices(76)
D=np.sqrt(1.+(I!=J))
def prep(u,target):
    # The coefficient of the W quadratic is only needed on diagonal rho blocks.
    v=u[76:].reshape(11,127,76)
    A=np.empty((11,127,127))
    for i,b in enumerate(v):
        phi=b[:,I]*b[:,J]*D
        A[i]=(phi@target)@phi.T
    z=u[76:]
    G=(z@z.T)**2
    G=G.reshape(11,127,11,127).transpose(0,2,1,3).copy()
    norm=0.
    for p in range(0,len(target),128):
        m=target[p:p+128];norm+=np.sum(m*m)
    return G,A,norm
def h1(q,v,w,o,h0):
    p=h0-(v.T*(w*o[:,None,:]).sum(2).ravel())@v
    lam,R=np.linalg.eigh(p)
    ix,jx=linear_sum_assignment(-np.abs(q@R))
    byrow=np.empty_like(lam);byrow[ix]=lam[jx]
    residual=(q.T*byrow)@q-p
    ev=np.empty_like(lam);ev[jx]=np.sum((q@residual)*q,axis=1)[ix]
    err=np.sum(residual**2)
    deriv=2*((R*ev)@R.T-residual)
    neg=R[:,lam<0]
    gap=-2*lam[lam<0].sum()+.5*np.sum(o*o)
    return err,deriv,gap,-2*neg@neg.T
class Joint:
    def __init__(self,u,w,o,h0,reference,gap_target,weight=.08):
        self.q=u[:76];self.v=u[76:]
        self.w0=w;self.o0=o
        self.h0=h0;self.tgt=gap_target
        self.alpha=weight
        self.G,self.A,self.ct=prep(u,reference)
        self.step=.025
        self.offscale=3.
    def unpack(self,x):
        return self.w0+x[:self.w0.size].reshape(self.w0.shape)*self.step,self.o0+x[self.w0.size:].reshape(self.o0.shape)*self.step*self.offscale
    def objective(self,x):
        w,o=self.unpack(x)
        # Z[r,s] = G[r,s] W[s]. M[r] = sum_s Z[r,s] Z[r,s]^T.
        Z=self.G@w[None]
        M=(Z@Z.swapaxes(2,3)).sum(1)
        grad=4*((M-self.A)@w)
        e2=np.sum(w*((M-2*self.A)@w))+self.ct
        e1,P,gap,dp=h1(self.q,self.v,w,o,self.h0)
        slack=gap-self.tgt
        # A soft gap term cannot send the result off along a singular normal.
        mul=.004 if slack>=0 else .12
        h=self.alpha*P+2*mul*slack*dp
        rho=-np.sum((self.v@h)*self.v,axis=1).reshape(11,127)
        wg=grad+rho[:,:,None]*o[:,None,:]
        og=(rho[:,:,None]*w).sum(1)+2*mul*slack*o
        # Penalize movement away from the original solution; smooth the l1 corners.
        reg=1.e-7
        ws=np.sqrt(w*w+1.e-14);sumw=w.sum(1)+o
        off=np.sqrt(sumw**2+1.e-14)
        g=.5*(ws.sum(1)+off)
        lcu=reg*np.sum(g*g)
        wg+=reg*g[:,None,:]*(w/ws+(sumw/off)[:,None,:])
        og+=reg*g*sumw/off
        loss=e2+self.alpha*e1+mul*slack**2+lcu+1.e-8*(x@x)
        der=np.r_[wg.ravel(),self.offscale*og.ravel()]*self.step+2.e-8*x
        self.last=dict(gram_e2_sq=e2,gram_e1_sq=e1,gap_shift=slack,loss=loss)
        return loss,der
    def check(self):
        rng=np.random.default_rng(8723)
        x=np.zeros(self.w0.size+self.o0.size)
        _,g=self.objective(x)
        errors=[]
        for start,end in ((0,self.w0.size),(self.w0.size,len(x))):
            d=np.zeros_like(x);d[start:end]=rng.normal(size=end-start)
            d/=np.linalg.norm(d)
            eps=3.e-5
            fd=(self.objective(x+d*eps)[0]-self.objective(x-d*eps)[0])/(2*eps)
            errors.append(dict(finite_difference=fd,analytic=g@d,diff=abs(fd-g@d)))
        return errors
    def fit(self,limit):
        x=np.zeros(self.w0.size+self.o0.size)
        self.objective(x)
        initial=self.last
        fit=minimize(self.objective,x,jac=True,method='L-BFGS-B',options=dict(maxiter=limit,maxcor=5,gtol=1.e-11,ftol=1.e-14,maxls=15))
        self.objective(fit.x)
        w,o=self.unpack(fit.x)
        return w,o,dict(start=initial,final=self.last,iterations=fit.nit,calls=fit.nfev,status=str(fit.message),
                        W_norm_change=np.linalg.norm(w-self.w0),offset_norm_change=np.linalg.norm(o-self.o0))

