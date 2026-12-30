# SPDX-License-Identifier: Apache-2.0
"""Sphere-constrained DFTHC fitting, compact preconditioned L-BFGS on CUDA."""
import os,time,argparse,json
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from raw import *
import torch as t
t.set_num_threads(2)
device='cuda'
def gpu(x,dtype=t.float32):
    return t.as_tensor(x,device=device,dtype=dtype)
def cpu(x):
    return x.detach().cpu().numpy()
def norm(u):
    return u/u.square().sum(-1,True).clamp(min=1e-18).sqrt()
def seed(f,R,B,C,seed):
    rng=np.random.default_rng(seed)
    v=f['v']
    idx=np.where(i!=j)[0]
    scales=np.maximum(v.diagonal(),0.)
    strength=unpack(scales)**.5
    np.fill_diagonal(strength,0)
    # prefer chemically local directions without hand-picked orbitals
    ids=idx[np.argsort(-scales[idx])]
    num=(B-n)*R
    ids=rng.choice(ids,size=num,replace=False,p=scales[ids]**.58/(scales[ids]**.58).sum())
    u=np.zeros((R,B,n))
    u[:,:n]=np.eye(n)
    u[:,n:]=np.eye(n)[i[ids]].reshape(R,-1,n)+rng.choice([-1.,1.],size=(R,B-n,1))*np.eye(n)[j[ids]].reshape(R,-1,n)
    u+=rng.normal(size=u.shape)*(.36*(abs(u)@strength)+.0001)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    z=u[:,:,i]*u[:,:,j]*fac
    p=f['p'][:,:R*C]
    d=f['d'][:R*C]
    y=(p*np.sqrt(d)).T.reshape(C,R,-1).transpose(1,2,0)
    w=np.linalg.solve(z@z.transpose(0,2,1)+.005*np.eye(B),z@y)
    return u,w
class Fit:
    def __init__(self,v,shape,dt=t.float32):
        self.v=gpu(v,dt)
        self.r,self.b,self.c=shape
        self.ind=gpu(i*n+j,t.long)
        self.fac=gpu(fac,dt)
        m=np.arange(n*(n+1)//2)
        ix=np.zeros((n,n),np.int64)
        ix[i,j]=ix[j,i]=m
        self.ix=gpu(ix.ravel(),t.long)
        self.alpha=gpu(0.,dt)
        self.w0=None
        self.reg=None
        self.project=None
    def split(self,x):
        r,b,c=self.r,self.b,self.c
        return x[:r*b*n].view(r,b,n),x[r*b*n:].view(r,b,c)
    def forward(self,u,w):
        r,b,c=self.r,self.b,self.c
        z=t.index_select((u.unsqueeze(-1)*u.unsqueeze(-2)).flatten(-2),-1,self.ind)*self.fac
        y=(w.mT@z).reshape(r*c,-1)
        return z,y
    def value_grad(self,x):
        r,b,c=self.r,self.b,self.c
        u,w=self.split(x)
        length=u.square().sum(-1,True).sqrt()
        u=u/length
        if self.project is not None:u=self.project(u)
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
        du=(du-(du*u).sum(-1,True)*u)/length
        return loss,t.cat([du.flatten(),dw.flatten()]),err2
    def pre(self,x,eps=.002):
        u,w=self.split(x)
        z,y=self.forward(norm(u),w)
        r,b,c=self.r,self.b,self.c
        yy=y@y.T
        gram=yy.reshape(r,c,r,c).diagonal(dim1=0,dim2=2).permute(2,0,1)
        mu=(w@gram*w).sum(-1,True).clamp(min=0.)
        # Include the diagonal term of the transposed Gauss-Newton block
        d=(mu+.002*w.square().sum(-1,True)+eps**2)
        uz=1./(2*d)
        q=t.linalg.inv(gram+eps*t.eye(c,device=device,dtype=x.dtype))
        p=t.linalg.inv(z@z.mT+(.02+eps)*t.eye(b,device=device,dtype=x.dtype))
        return uz*x[:r*b*n].view(r,b,n).square().sum(-1,True),q,p
    def h0(self,g,pre):
        gu,gw=self.split(g)
        u,q,p=pre
        return t.cat([(gu*u).flatten(),(p@gw@q).flatten()])
def train(F,x,steps=4000,hist=10,update=100,eps=.002,report=500,callback=None):
    """Fixed-memory two-loop recursion with graph-captured Armijo retry."""
    pre=F.pre(x,eps)
    m=hist
    s=x.new_zeros(m,x.numel())
    y=t.zeros_like(s)
    rho=x.new_zeros(m)
    base=x.clone()
    grad=t.zeros_like(x)
    cost=x.new_full((),float('inf'))
    rss=cost.clone()
    step=x.new_zeros(())
    slope=x.new_zeros(())
    count=x.new_zeros(())
    gamma=x.new_full((),.02)
    def loop():
        val,g,err=F.value_grad(x)
        accept=(val<=cost+.0001*step*slope) | ((step<1.e-5)&t.isfinite(val))
        ds=x-base
        dg=g-grad
        prod=ds@dg
        good=(prod>1.e-21)&accept
        base.copy_(t.where(accept,x,base))
        grad.copy_(t.where(accept,g,grad))
        cost.copy_(t.where(accept,val,cost))
        rss.copy_(t.where(accept,err,rss))
        count.add_(accept)
        # Rejected moves do not update curvature. Keep the existing pairs.
        for arr,new in ((s,ds),(y,dg),(rho,1/prod.clamp(min=1.e-21))):
            arr.copy_(t.where(good,t.cat([arr[1:],new.unsqueeze(0)]),arr))
        a=[]
        d=grad
        for k in range(m-1,-1,-1):
            coeff=(s[k]@d)*rho[k]
            a.append(coeff)
            d=d-coeff*y[k]
        scaled=F.h0(d,pre)
        gamma.copy_(t.where(good,(prod/(dg@F.h0(dg,pre)).clamp(min=1.e-21)).clamp(.000001,10),gamma))
        d=scaled*gamma
        for k in range(m):
            coeff=(y[k]@d)*rho[k]
            d=d+(a[-1-k]-coeff)*s[k]
        slope.copy_(-(d@grad))
        step.copy_(t.where(accept,1.,step*.25))
        x.copy_(base-step*d)
    start=time.monotonic()
    stream=t.cuda.Stream()
    stream.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(stream):
        for _ in range(3):loop()
    t.cuda.current_stream().wait_stream(stream)
    graph=t.cuda.CUDAGraph()
    with t.cuda.graph(graph):loop()
    for k in range(0,steps,update):
        for _ in range(min(update,steps-k)):graph.replay()
        tick=min(k+update,steps)
        if tick%report==0 or tick==steps or k==0:
            print(tick,'acc',int(count),'error',float(rss.sqrt()),'cost',float(cost),'gamma',float(gamma),'elapsed',round(time.monotonic()-start,2),flush=True)
            if callback is not None:callback(base,tick)
        if tick!=steps:
            for a,b in zip(pre,F.pre(base,eps)):a.copy_(b)
            x.copy_(base)
            step.zero_()
    return base.clone()
def asvec(u,w):
    return t.cat([u.flatten(),w.flatten()])
def save(F,x,path):
    u,w=F.split(x)
    np.savez(path,u=cpu(norm(u)),w=cpu(w))
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--shape",type=int,nargs=3,default=[9,127,45])
    parser.add_argument("--seed",type=int,default=173)
    parser.add_argument("--start")
    parser.add_argument("--steps",type=int,default=4500)
    parser.add_argument("--eps",type=float,default=.004)
    parser.add_argument("--hist",type=int,default=8)
    args=parser.parse_args()
    print(args,t.__version__,t.cuda.get_device_name())
    f=np.load('reference.npz')
    if args.start:
        init=np.load(args.start)
        u,w=init['u'],init['w']
    else:
        u,w=seed(f,*args.shape,args.seed)
    F=Fit(f['v'],w.shape)
    x=asvec(gpu(u),gpu(w))
    print('start',float(F.value_grad(x)[2].sqrt()))
    x=train(F,x,steps=args.steps,hist=args.hist,eps=args.eps,callback=lambda v,k:save(F,v,args.out))
    print('gpu',t.cuda.max_memory_allocated())
if __name__=='__main__':main()
