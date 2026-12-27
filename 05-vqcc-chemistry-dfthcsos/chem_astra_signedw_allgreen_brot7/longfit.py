# SPDX-License-Identifier: Apache-2.0
"""Signed low-damping refinement at the requested size."""
from accelerate import *
class Long(Fast):
    def regularizer(self,u,w,z,y):
        val,du,dw=super().regularizer(u,w,z,y)
        d=(w.abs()-.288).clamp(min=0.)
        return val+.00020*d.square().sum(),du,dw+.00040*d*w.sign()
    def pre(self,x,eps):
        a,w=self.split(x)
        u=norm(a)
        z,y=self.forward(u,w)
        y=y.view(self.r,self.c,-1)
        gram=y@y.mT
        A=(w@y).flatten(0,1)
        U=u.flatten(0,1)
        K=(A@A.T)*(U@U.T)
        diag=K.diagonal()
        diag.add_(.005*diag+.00012*diag.mean())
        P=t.cholesky_inverse(t.linalg.cholesky(K))*.5
        length=a.norm(dim=-1).flatten()
        P*=length[:,None]*length[None,:]
        return P,self.inverse(w,gram,eps),U
def main(src,name):
    M,A,G,D=setup()
    d=D/np.linalg.norm(D)
    target=M+.00232*np.outer(d,d)
    f=np.load(src+'.npz')
    U,W=fit(target,f['V'],f['W'],[
        (8800,.00013,1.05e-5,6.e-7,2.e-10,2.4e-6),
        (8000,.00009,1.55e-5,4.e-7,1.e-10,1.e-6),
        (6400,.00006,2.85e-5,2.e-7,1.e-10,4.e-7)],name,Long)
    measure(U,W,M,A,G,D,name+'-continuous',prices=(.39,.49,.59,.65,.79))
    print('peak',t.cuda.max_memory_reserved(),flush=True)
if __name__=='__main__':main(*sys.argv[1:])
