# Modified by #106 for direct dispatch, host limit and staged locking.
# SPDX-License-Identifier: Apache-2.0
"""Fast signed and positive L-BFGS continuation between global LM stages.
Compact limited-memory inverse with transported tangent step and FP64 residual anchors.
"""
from lm_engine import *
class History:
    def __init__(self,n,m):
        self.ds=t.zeros((m,n),device='cuda',dtype=t.float32)
        self.dg=t.zeros_like(self.ds)
        self.R=t.zeros((m,m),device='cuda',dtype=t.float64)
        self.scale=gpu(1.)
    def clear(self):
        for v in (self.ds,self.dg,self.R):v.zero_()
        self.scale.fill_(1.)
    def insert(self,s,y,metric):
        sy=s@y
        norm=sy.clamp_min(1.e-50).rsqrt()
        a=(s*norm).float()
        b=(y*norm).float()
        K=self.R[1:,1:].clone()
        c=K@(self.ds[1:]@b).double()
        self.R[:-1,:-1].copy_(K)
        self.R[:-1,-1].copy_(-c)
        self.R[-1,-1].fill_(1.)
        for arr,item in [(self.ds,a),(self.dg,b)]:
            arr[:-1].copy_(arr[1:].clone())
            arr[-1].copy_(item)
        self.scale.copy_((sy/(y@metric(y)).clamp_min(1.e-50)).clamp(1.e-5,20.))
        return sy
    def apply(self,g,metric):
        a=self.R@(self.ds@g.float()).double()
        v=self.scale*metric(g-(a.float()@self.dg).double())
        b=self.R.T@(a-(self.dg@v.float()).double())
        return v+(b.float()@self.ds).double()

