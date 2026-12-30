# SPDX-License-Identifier: Apache-2.0
"""Sphere preconditioning transported to the unlocked subspace of a Givens chart."""
from quantize import *
class Transport(Seven):
    def pre(self,x,eps):
        a,w=self.split(x)
        u,mass,co,si=self.forward_angles(a)
        z,y=self.forward(u,w)
        y=y.view(self.r,self.c,-1)
        gram=y@y.mT
        A=(w@y).flatten(0,1)
        U=u.flatten(0,1)
        K=(A@A.T)*(U@U.T)
        diag=K.diagonal()
        # Missing tangent directions remove some of the inter-row compensation.
        ridge=.027+1.35*self.frac
        diag.add_(ridge*diag+.00045*diag.mean())
        P=t.cholesky_inverse(t.linalg.cholesky(K))*(.5*(1+ridge))
        scale=mass/(mass.square()+.0017**2)*self.mask
        return P,self.inverse(w,gram,eps),scale,co,si
    def push(self,velocity,co,si):
        # Input is tangent speed, not angular speed (mass already absorbed).
        dv=t.index_select(velocity,-1,self.ids)
        u=t.zeros_like(velocity[...,:1]);idx=0
        for perm,_,k in self.levels:
            v=t.index_select(u,-1,perm)
            m=v[...,:k];s=si[...,idx:idx+k];c=co[...,idx:idx+k]
            d=dv[...,idx:idx+k]
            u=t.cat((t.stack((m*c-d*s,m*s+d*c),dim=-1).flatten(-2),v[...,k:]),-1)
            idx+=k
        return t.index_select(u,-1,self.leaf)
    def h0(self,g,pre):
        ga,gw=self.split(g)
        P,Q,scale,co,si=pre
        v=self.push(ga*scale,co,si)
        du=(P@v.view(-1,n)).view_as(v)
        da=self.backward_angles(du,scale,co,si)
        return asvec(da,(Q@gw.unsqueeze(-1)).squeeze(-1))
if __name__=='__main__':
    args=[]
    for job in sys.argv[2:]:
        tr,out,mode,order,power,reg=job.split(':')
        args.append((tr,out,mode,order,float(power),float(reg)))
    quantize(sys.argv[1],args,Transport)
