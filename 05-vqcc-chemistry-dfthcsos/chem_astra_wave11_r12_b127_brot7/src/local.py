# SPDX-License-Identifier: Apache-2.0
"""Localized signed refits. Reduce the largest row contributions before rounding."""
from common import *
from continuation import PathFit
from fresh import cone_step
class Local(Fit):
    def __init__(self,M,shape):
        super().__init__(M,shape)
        self.price=gpu(0.);self.loc=gpu(0.);self.risk=gpu(0.)
        self.reg=self.penalties
    inverse=PathFit.inverse
    def penalties(self,u,w,z,y):
        val,du,dw=PathFit.regularizer(self,u,w,z,y)
        Y=y.view(self.r,self.c,-1)
        P=w@Y
        # The infinitesimal angular RMS error of one projector is
        # proportional to ||sum_c W_bc Y_c|| times subtree amplitude.
        dP=2*self.risk*P
        dY=w.mT@dP
        gz=w@dY
        H=t.index_select(gz/self.fac,-1,self.ix).reshape(-1,n,n)
        g=2*(H@u.reshape(-1,n,1)).reshape_as(u)
        return val+self.risk*P.square().sum(),du+g,dw+dP@Y.mT+z@dY.mT
    def pre(self,x,eps):
        a,w=self.split(x)
        u=norm(a)
        z,y=self.forward(u,w);y=y.view(self.r,self.c,-1)
        H=y@y.mT
        A=(w@y).flatten(0,1);U=u.flatten(0,1)
        K=(A@A.T)*(U@U.T)
        diag=K.diagonal()
        diag.add_(.008*diag+.00012*diag.mean()+60*self.loc)
        P=t.cholesky_inverse(t.linalg.cholesky(K))*.5
        length=a.norm(dim=-1).flatten()
        P*=length[:,None]*length[None,:]
        return P,self.inverse(w,H,eps),U
    def h0(self,g,pre):
        a,b=self.split(g)
        P,Q,U=pre
        d=P@a.view(-1,n)
        return asvec(d-(d*U).sum(-1,True)*U,(Q@b.unsqueeze(-1)).squeeze(-1))
def local(src,dst,stages):
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    u,w=loadvw(src)
    F=Local(M+.0021*np.outer(D,D),w.shape)
    x=asvec(gpu(u),gpu(w))
    fn=solver(F,x,hist=15,eps=.00009)
    start=time.monotonic()
    for k,(steps,price,loc,risk) in enumerate(stages):
        F.price.fill_(price);F.loc.fill_(loc);F.risk.fill_(risk)
        for it in range(0,steps,1200):
            x=fn(x,min(1200,steps-it))
            V,W=F.split(x)
            u=cpu(norm(V)).astype(float);w=cpu(W).astype(float)
            y=makeY(u,w)
            a=w@y.reshape(len(w),w.shape[2],-1)
            print(dst,k,it+min(1200,steps-it),'e2',1e3*np.linalg.norm(y.T@y-M),'IPR',float((1/(u**4).sum(2)).mean()),
                 'risk',np.linalg.norm(a),'max',np.linalg.norm(a,axis=2).max(),'excess',calc(u,w,M)[1],
                 'time',round(time.monotonic()-start,1),flush=True)
        savevw(dst+str(k),u,w,M)
if __name__=='__main__':
    init()
    local('base','loc',[(4800,3.8e-6,9.e-9,1.8e-6),(6000,2.4e-6,2.8e-9,8.e-7),(5400,1.e-6,4.e-10,1.e-7)])
    clear()
