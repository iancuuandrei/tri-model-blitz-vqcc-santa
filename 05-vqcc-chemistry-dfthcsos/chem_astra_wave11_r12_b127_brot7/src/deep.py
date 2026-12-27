# SPDX-License-Identifier: Apache-2.0
"""High-accuracy signed fit with a quadratic charge for unresolved angular motion."""
from local import *
from structure import anneal
class Tail(Local):
    def __init__(self,M,shape,k=16):
        super().__init__(M,shape)
        self.Q=gpu(np.load('reference.npz')['p'][:,:k].copy())
    def penalties(self,u,w,z,y):
        val,du,dw=PathFit.regularizer(self,u,w,z,y)
        Y=y.view(self.r,self.c,-1)
        P=w@Y
        tail=P-(P@self.Q)@self.Q.T
        dP=2*self.risk*tail
        dY=w.mT@dP
        gz=w@dY
        H=t.index_select(gz/self.fac,-1,self.ix).reshape(-1,n,n)
        g=2*(H@u.reshape(-1,n,1)).reshape_as(u)
        return val+self.risk*tail.square().sum(),du+g,dw+dP@Y.mT+z@dY.mT
def study():
    M,A,G,D=reference();D=D/np.linalg.norm(D)
    u,w=loadvw('loc2')
    F=Tail(M+.0021*np.outer(D,D),w.shape)
    x=asvec(gpu(u),gpu(w))
    fn=solver(F,x,hist=15,eps=.000047)
    start=time.monotonic()
    for k,(steps,price,loc,risk) in enumerate([(8400,1.3e-6,1.1e-9,3.8e-5),(9600,6.e-7,4.0e-10,1.4e-5),(7200,3.0e-7,1.e-10,1.e-6)]):
        F.price.fill_(price);F.loc.fill_(loc);F.risk.fill_(risk)
        for it in range(0,steps,1200):
            x=fn(x,min(1200,steps-it))
            V,W=F.split(x)
            u=cpu(norm(V)).astype(float);w=cpu(W).astype(float)
            y=makeY(u,w)
            a=w@y.reshape(len(w),w.shape[2],-1)
            tail=a-(a@cpu(F.Q))@cpu(F.Q).T
            print('tail',k,it+min(1200,steps-it),'e2',1e3*np.linalg.norm(y.T@y-M),'IPR',float((1/(u**4).sum(2)).mean()),
                 'risk',np.linalg.norm(a),'tail',np.linalg.norm(tail),'excess',calc(u,w,M)[1],
                 'time',round(time.monotonic()-start,1),flush=True)
        savevw('tail'+str(k),u,w,M)
if __name__=='__main__':
    init()
    study()
    clear()
    anneal('tail2','tree3',491,10200)
