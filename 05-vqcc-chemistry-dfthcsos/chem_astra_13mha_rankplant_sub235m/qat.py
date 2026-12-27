# SPDX-License-Identifier: Apache-2.0
"""Quantization-aware fitting in spherical angles. Freeze the heavy branches first."""
from regular import *
from angles import *
class Angles(Fit):
    def __init__(self,v,shape,b,dt=t.float32):
        super().__init__(v,shape,dt)
        self.step=2*np.pi/2**b
        self.leaf=gpu(leaves,t.long)
        self.perm=gpu(perm,t.long)
        self.ileaf=gpu(np.argsort(leaves),t.long)
        self.iperm=gpu(np.argsort(perm),t.long)
        self.mask=gpu(np.ones((self.r,self.b,n-1)),dt)
        self.ste=gpu(0.,dt)
        self.anchor=t.zeros_like(self.mask)
    def forward_angles(self,a):
        c=a.cos()
        s=a.sin()
        nodes=[]
        u=t.ones_like(a[...,:1])
        for h in range(6):
            nodes.append(u)
            k=slice(2**h-1,2**(h+1)-1)
            u=t.stack([c[...,k]*u,s[...,k]*u],dim=-1).flatten(-2)
        u=t.index_select(u,-1,self.perm)
        nodes.append(u[...,:12])
        v=t.stack([c[...,63:]*u[...,:12],s[...,63:]*u[...,:12]],dim=-1).flatten(-2)
        return t.index_select(t.cat([v,u[...,12:]],dim=-1),-1,self.leaf),t.cat(nodes,dim=-1),c,s
    def backward_angles(self,gu,rad,c,s):
        g=t.index_select(gu,-1,self.ileaf)
        parts=[]
        for h in range(6,-1,-1):
            k=slice(2**h-1,2**(h+1)-1)
            left,right=g[...,:24:2],g[...,1:24:2]
            if h!=6:left,right=g[...,::2],g[...,1::2]
            parts.append(c[...,k]*right-s[...,k]*left)
            v=c[...,k]*left+s[...,k]*right
            if h==6:v=t.index_select(t.cat([v,g[...,24:]],dim=-1),-1,self.iperm)
            g=v
        return t.cat(parts[::-1],dim=-1)*rad
    def project_theta(self,a):
        return a+self.ste*(self.step*t.round(a/self.step)-a)
    def value_grad(self,x):
        r,b,c=self.r,self.b,self.c
        a,w=self.split(x)
        u,mass,co,si=self.forward_angles(self.project_theta(a))
        z,y=self.forward(u,w)
        res=t.addmm(self.v,y.T,y,beta=-1.)
        err2=res.square().sum()
        loss=.25*err2
        g=(y@res).view(r,c,-1)
        dw=z@g.mT
        gz=w@g
        gu=t.index_select(gz/self.fac,-1,self.ix).reshape(-1,n,n)
        du=2*(gu@u.reshape(-1,n,1)).reshape(r,b,n)
        if self.reg is not None:
            reg,add_u,add_w=self.reg(u,w,z,y)
            loss=loss+reg
            dw=dw+add_w
            du=du+add_u
        da=self.backward_angles(du,mass,co,si)
        return loss,t.cat([(da*self.mask).flatten(),dw.flatten()]),err2
    def split(self,x):
        r,b,c=self.r,self.b,self.c
        return x[:r*b*(n-1)].view(r,b,n-1),x[r*b*(n-1):].view(r,b,c)
    def pre(self,x,eps=.002):
        a,w=self.split(x)
        u,mass,_,_=self.forward_angles(a)
        z,y=self.forward(u,w)
        r,b,c=self.r,self.b,self.c
        yy=y@y.T
        gram=yy.reshape(r,c,r,c).diagonal(dim1=0,dim2=2).permute(2,0,1)
        mu=(w@gram*w).sum(-1,True).clamp(min=0.)
        d=mu+.002*w.square().sum(-1,True)+eps**2
        uz=1./(2*d*(mass.square()+.002**2))
        q=t.linalg.inv(gram+eps*t.eye(c,device=device,dtype=x.dtype))
        p=t.linalg.inv(z@z.mT+(.02+eps)*t.eye(b,device=device,dtype=x.dtype))
        return uz,q,p
    def freeze(self,x,frac):
        a,w=self.split(x)
        u,mass,_,_=self.forward_angles(a)
        _,y=self.forward(u,w)
        r,b,c=self.r,self.b,self.c
        gram=(y@y.T).reshape(r,c,r,c).diagonal(dim1=0,dim2=2).permute(2,0,1)
        sensitivity=(w@gram*w).sum(-1,True).clamp(min=1e-8).sqrt()
        delta=t.round(a/self.step)*self.step-a
        priority=mass.abs()*sensitivity*(1.005-(2*delta.abs()/self.step).clamp(max=1))**1.5
        priority=t.where(self.mask==0,1.e9,priority)
        ids=t.topk(priority.flatten(),round(frac*a.numel()),sorted=False).indices
        self.mask.view(-1)[ids]=0
        a.copy_(t.where(self.mask==0,t.round(a/self.step)*self.step,a))
def run(name,src,b,steps,alpha=1e-7,frac=(.06,.135,.23,.33,.46,.60,.75,.9,1.),ste=0,shift=.00187):
    d=np.load('density.npy')
    D=gpu(d)
    f=np.load('reference.npz')
    t0=np.load(src+'.npz')
    au=t0['u'].astype(float)
    u,w=gpu(au),gpu(t0['w'])
    proj=pack(d)/np.linalg.norm(d)
    a=gpu(encode(au))
    F=Angles(f['v']+shift*np.outer(proj,proj),w.shape,b)
    F.reg=make_reg(D,alpha,.00004)
    print(name,src,w.shape,b,'max encoding error',float((u-F.forward_angles(a)[0]).abs().max()),flush=True)
    def measure(x):
        a,w=F.split(x)
        qa=t.round(a/F.step)*F.step
        u=F.forward_angles(qa)[0]
        print('quantized',float(F.value_grad(asvec(qa,w))[2].sqrt()),'lambda proxy',float(norm_proxy(u,w,D)),flush=True)
        return a,w,u
    x=asvec(a,w)
    measure(x)
    for k,j in enumerate(frac):
        F.freeze(x,j)
        F.ste.fill_(ste if j<1 else 0.)
        print('freeze',j,flush=True)
        x=train(F,x,steps=steps if j<1 else 2*steps,hist=8,eps=.001,report=2000)
        a,w,u=measure(x)
        np.savez(name+'.npz',u=cpu(u),angle_words=words(cpu(a).astype(float),b),w=cpu(w),bits=b,progress=j)
if __name__=='__main__':
    run('q10','br2',10,270,2.e-7)
    run('q8','br2',8,350,2.e-7)
    run('q7','br2',7,350,2.e-7,ste=.04)
    run('q6','br2',6,250,2.e-7,ste=.03)
