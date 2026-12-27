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
