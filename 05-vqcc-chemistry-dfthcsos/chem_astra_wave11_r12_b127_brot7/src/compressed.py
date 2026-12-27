# SPDX-License-Identifier: Apache-2.0
"""Exact rank-two single and paired edits, interleaved with compressed weight fits."""
from solve import *
# Modified for the cold ADMM study. See NOTICE.wave10.
from dual import pack
import gc
from itertools import combinations
F64=t.float64
def dot(x,y):return (x*y).sum(-1)
class Table:
    def __init__(self,M,E,W,Q,bits=7):
        self.mod=1<<bits
        self.unit=2*np.pi/self.mod
        self.M=M
        self.E=E
        self.r,self.b,self.c=W.shape
        self.m=self.r*self.b
        self.w=W
        self.q=Q.reshape(self.m,n-1)
        self.i=gpu(i,t.long);self.j=gpu(j,t.long)
        self.a=self.i*n+self.j
        self.fac=gpu(fac,F64)
        ids=np.zeros((n,n),np.int64)
        ids[i,j]=ids[j,i]=np.arange(len(i))
        self.iu=gpu(ids.flatten(),t.long)
    def decode(self,q):
        angle=q*(self.unit)
        co=angle.cos();si=angle.sin()
        # The expressions above should never perform the angle arithmetic in fp32.
        assert co.dtype==F64
        u=q.new_zeros((*q.shape[:-1],n))
        u[...,0]=1.
        for k,(p,r) in enumerate(self.E):
            u[...,r]=u[...,p]*si[...,k]
            u[...,p].mul_(co[...,k])
        return norm(u)
    def projectors(self,u):
        return t.index_select(u,-1,self.i)*t.index_select(u,-1,self.j)*self.fac
    def unpack(self,p):
        return t.index_select(p/self.fac,-1,self.iu).view(-1,n,n)
    def residual(self):
        U=self.decode(self.q)
        Z=self.projectors(U).view(self.r,self.b,-1)
        Y=self.w.mT@Z
        v=Y.flatten(0,1)
        E=t.addmm(self.M,v.T,v,beta=-1.)
        return U,Z,Y,E
class Compressed:
    # Freeze projectors and work entirely in their Gram space.
    def __init__(self,table,price=6.6e-6):
        u,z,y,e=table.residual()
        self.r,self.b,self.c=table.r,table.b,table.c
        b=self.b;r=self.r
        allz=z.flatten(0,1)
        self.G=(allz@allz.T).reshape(r,b,r,b).permute(0,2,1,3).contiguous().float()
        self.A=((z@e)@z.mT).float()
        self.K=(table.w@table.w.mT).float()
        self.start=e.square().sum().float()
        self.p=price
    def pre(self,x,eps):
        w=x.view(self.r,self.b,self.c)
        S=self.G.diagonal(dim1=0,dim2=1).permute(2,0,1)
        h=w.mT@S@w
        p=t.linalg.inv_ex(S+(.007+eps)*t.eye(self.b,device=device))[0]
        q=t.linalg.inv_ex(h+eps*t.eye(self.c,device=device))[0]
        return p,q
    def h0(self,g,pre):
        p,q=pre
        return (p@g.view(self.r,self.b,self.c)@q).flatten()
    def value_grad(self,x):
        w=x.view(self.r,self.b,self.c)
        delta=w@w.mT-self.K
        response=(self.G@delta[None]@self.G.mT).sum(1)
        err2=self.start+((response+2*self.A)*delta).sum()
        grad=(response+self.A)@w
        wa=(w.square()+2.e-13).sqrt()
        s=w.sum(1,True)
        a=wa.sum(1,True)
        sa=(s.square()+1.e-13).sqrt()
        term=a+.465*sa
        val=self.p/16*(term.square()-1.465**2*sa.square()).sum()
        add=self.p/8*(term*w/wa+(.465*term-1.465**2*sa)*s/sa)
        return .25*err2+val,(grad+add).flatten(),err2


