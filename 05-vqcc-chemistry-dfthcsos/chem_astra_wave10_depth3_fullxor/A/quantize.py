# SPDX-License-Identifier: Apache-2.0
"""Signed angle training in an explicit Givens chart. Every accepted table is decoded again."""
from accelerate import *
from angular import Chart
from topology import encode_on,decode_on

class Seven(Penalty,Chart):
    def __init__(self,M,shape,E):
        Chart.__init__(self,M,shape,E,0.)
        self.penalties()
        self.noise=t.zeros_like(self.mask)
        self.noise_weight=gpu(0.)
        self.frac=gpu(0.)
    def pre(self,x,eps):
        a,w=self.split(x)
        z,gram,mass,mu=self.stiffness(x)
        damp=eps*mu.mean()+.00004*w.square().sum(-1,True)
        uz=1./(2*(mu+damp)*(mass.square()+.0015**2))
        return uz,self.inverse(w,gram,eps)
    inverse=Fast.inverse
