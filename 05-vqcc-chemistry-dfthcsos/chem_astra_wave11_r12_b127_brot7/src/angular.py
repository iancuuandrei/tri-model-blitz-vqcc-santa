# SPDX-License-Identifier: Apache-2.0
# Modified for the cold ADMM study. See NOTICE.wave10.
"""Exact pullback, normalized by subtree mass. Supports any ordered chart."""
from shrink import *
from topology import encode_on,decode_on
from dual import pack

class Chart(Fit):
    def __init__(self,v,shape,edges,price=6.6e-6,dtype=t.float32):
        super().__init__(v,shape,dtype)
        self.step=np.pi/64.
        self.mask=gpu(np.ones(shape[:2]+(n-1,)),dtype)
        self.ste=gpu(0.,dtype)
        self.penalty=gpu(0.,dtype)
        self.metric=t.zeros_like(self.mask)
        self.edges=edges
        active=[0];todo=list(range(n-1));self.levels=[]
        allids=[]
        while todo:
            split=[];idx=[];new=[]
            for k in todo:
                p,q=edges[k]
                if p in active and p not in split:
                    split.append(p);idx.append(k);new.extend((p,q))
            assert split
            rest=[p for p in active if p not in split]
            order=[active.index(i) for i in split+rest]
            self.levels.append((gpu(order,t.long),gpu(np.argsort(order),t.long),len(split)))
            active=new+rest
            allids.extend(idx)
            todo=[k for k in todo if k not in idx]
        self.ids=gpu(allids,t.long)
        self.undo=gpu(np.argsort(allids),t.long)
        self.leaf=gpu(np.argsort(active),t.long)
        self.ileaf=gpu(active,t.long)
        self.reg=priced(np.zeros(shape),0.,price) if price else None
    def split(self,x):
        r,b,c=self.r,self.b,self.c
        return x[:r*b*(n-1)].view(r,b,n-1),x[r*b*(n-1):].view(r,b,c)
    def forward_angles(self,a):
        aa=t.index_select(a,-1,self.ids)
        co=aa.cos();si=aa.sin()
        u=t.ones_like(a[...,:1]);nodes=[];i=0
        for perm,_,k in self.levels:
            v=t.index_select(u,-1,perm)
            mass=v[...,:k]
            nodes.append(mass)
            leaves=t.stack((mass*co[...,i:i+k],mass*si[...,i:i+k]),dim=-1).flatten(-2)
            u=t.cat((leaves,v[...,k:]),-1)
            i+=k
        return t.index_select(u,-1,self.leaf),t.index_select(t.cat(nodes,-1),-1,self.undo),co,si
    def backward_angles(self,du,mass,co,si):
        g=t.index_select(du,-1,self.ileaf)
        parts=[];i=n-1
        for _,rev,k in self.levels[::-1]:
            i-=k
            l,r=g[...,:2*k:2],g[...,1:2*k:2]
            c=co[...,i:i+k];s=si[...,i:i+k]
            parts.append(c*r-s*l)
            v=c*l+s*r
            g=t.index_select(t.cat((v,g[...,2*k:]),-1),-1,rev)
        return t.index_select(t.cat(parts[::-1],-1),-1,self.undo)*mass
    def value_grad(self,x):
        a,w=self.split(x)
        origin=getattr(self,"origin",0.)
        delta=a-origin-self.step*t.round((a-origin)/self.step)
        aa=a-self.ste*delta
        u,mass,co,si=self.forward_angles(aa)
        z,y=self.forward(u,w)
        res=t.addmm(self.v,y.T,y,beta=-1.)
        err2=res.square().sum()
        loss=.25*err2
        g=(y@res).view(self.r,self.c,-1)
        dw=z@g.mT
        gz=w@g
        gu=t.index_select(gz/self.fac,-1,self.ix).reshape(-1,n,n)
        du=2*(gu@u.reshape(-1,n,1)).reshape(self.r,self.b,n)
        if self.reg is not None:
            reg,add_u,add_w=self.reg(u,w,z,y)
            loss=loss+reg
            dw=dw+add_w
            du=du+add_u
        da=self.backward_angles(du,mass,co,si)
        pull=self.penalty*self.metric*delta
        return loss+.5*(pull*delta).sum(),asvec((da+pull)*self.mask,dw),err2
    def stiffness(self,x):
        a,w=self.split(x)
        u,mass,_,_=self.forward_angles(a)
        z,y=self.forward(u,w)
        y=y.reshape(self.r,self.c,-1)
        gram=y@y.mT
        mu=(w@gram*w).sum(-1,True).clamp(min=1.e-14)
        return z,gram,mass.abs(),mu
    def pre(self,x,eps=.002):
        a,w=self.split(x)
        z,gram,mass,mu=self.stiffness(x)
        d=mu+.002*w.square().sum(-1,True)+eps**2
        uz=1./(2*d*(mass.square()+.002**2))
        q=t.linalg.inv_ex(gram+eps*t.eye(self.c,device=device,dtype=x.dtype))[0]
        p=t.linalg.inv_ex(z@z.mT+(.02+eps)*t.eye(self.b,device=device,dtype=x.dtype))[0]
        return uz,q,p


