# SPDX-License-Identifier: Apache-2.0
"""Native CUDA full-grid straight-through trials, exact quantized refits and L1 regularization."""
from fit import *
from solve_sos import signed,tree,decode,assess
from metrics import basis,buildX,rank_table
t.backends.cuda.matmul.allow_tf32=False
def schedule(bro,reduce):
    # Sign-extended words give at most bro-1 independent output bits per slot.
    # Mask low bits monotonically in each slot across loaders, including the incoming batch.
    # For 7 bits keep 6,5,4,3 useful bits. The rank budget includes the transition.
    d=np.zeros(n-1,dtype=np.int64)
    if reduce:
        d[5:]=1;d[15:]=2;d[40:]=3
    return d

class Quant(Fit):
    def __init__(self,v,shape,bro,loss):
        super().__init__(v,shape)
        self.step=float(np.pi/2**(bro-1))
        self.qscale=gpu(2.**loss)
        self.bro=bro
    def quant(self,u):
        # Attached sign follows the parent component, so the root phase is irrelevant.
        a=[]
        for m in (64,32,16,8,4,2,1):
            k=min(n-m,m)
            x,y=u[...,:k],u[...,m:]
            p=t.where(x<0.,-1.,1.)
            theta=t.atan2(p*y,p*x)
            step=self.step*self.qscale[m-1:m+k-1]
            word=t.round(theta/step)*self.qscale[m-1:m+k-1]
            word=t.remainder(word+2**(self.bro-2),2**(self.bro-1))-2**(self.bro-2)
            a.append(word)
            sign=t.where(x*(word*self.step).cos()+y*(word*self.step).sin()<0.,-1.,1.)
            u=t.cat((sign*t.sqrt(x*x+y*y),u[...,k:m]),dim=-1)
        w=t.cat(list(reversed(a)),dim=-1)
        theta=w*self.step
        co,si=theta.cos(),theta.sin()
        q=t.where(u<0.,-1.,1.)
        for m in (1,2,4,8,16,32,64):
            k=min(n-m,m)
            p=q[...,:k]
            q=t.cat((p*co[...,m-1:m+k-1],q[...,k:],p*si[...,m-1:m+k-1]),dim=-1)
        return q,w

class Frozen(Fit):
    def __init__(self,v,shape,U,pen):
        super().__init__(v,shape)
        self.u=U
        self.z=gpu(basis(cpu(U).astype(float)))
        self.pen=pen
    def value_grad(self,x):
        r,b,c=self.r,self.b,self.c
        w=x.view(r,b,c)
        y=(w.mT@self.z).reshape(r*c,-1)
        res=t.addmm(self.v,y.T,y,beta=-1.)
        err=res.square().sum()
        dw=self.z@(y@res).view(r,c,-1).mT
        # Smooth squared l1, an upper bound on the nuclear norm squared of X.
        sm=(w.square()+1.e-10).sqrt()
        l1=sm.sum(1,True)
        loss=.25*err+self.pen*.25*l1.square().sum()
        dw=dw+.5*self.pen*(w/sm)*l1
        return loss,dw.flatten(),err
    def pre(self,x,eps=.002):
        _,q,p=super().pre(asvec(self.u,x),eps)
        return q,p
    def h0(self,g,pre):
        q,p=pre
        return (p@g.view(self.r,self.b,self.c)@q).flatten()

def trial(src,out,bro,drop,ste_steps=100,polish=420,pen=0.):
    z=np.load(src+'.npz'); w=gpu(z['w']);u=norm(gpu(z['u']))
    f=np.load('reference.npz');V=f['v'];loss=schedule(bro,drop)
    Q=Quant(V,w.shape,bro,loss)
    print(out,'shape',w.shape,'bits',bro,'grid',loss,'penalty',pen,flush=True)
    u0,w0=u,w
    init=Q.quant(u)[0]
    def e2(u,w):
        y=Q.forward(u,w)[1]
        return float(t.linalg.norm(t.addmm(Q.v,y.T,y,beta=-1.)))
    print('naive',e2(init,w))
    if ste_steps:
        # STE uses the identity derivative on the quantizer and tangent projection in Fit.
        # Forward and gradient agree on the decoded table. Armijo can reject grid jumps.
        for blend in (.33,.72,1.):
            Q.project=lambda v: norm(t.lerp(v,Q.quant(v)[0],blend))
            x=train(Q,asvec(u,w),steps=ste_steps,hist=6,eps=.002,report=ste_steps)
            u,w=Q.split(x)
            u=norm(u)
    qu,words=Q.quant(u)
    if e2(qu,w)>e2(init,w0):
        print('reverting STE moves that worsen raw error')
        qu,words=Q.quant(u0);w=w0
    words=cpu(words).astype(np.int64).reshape(-1,75)%(1<<bro)
    U=decode(words*Q.step,tree()).reshape(*w.shape[:2],n)
    print('post-STE',e2(qu,w),'max orientation gap',np.max(np.minimum(np.linalg.norm(U-cpu(qu),axis=-1),np.linalg.norm(U+cpu(qu),axis=-1))))
    F=Frozen(V,w.shape,gpu(U),pen)
    x=train(F,w.flatten().clone(),steps=polish,hist=8,eps=.0003,report=300)
    W=cpu(x).reshape(w.shape).astype(float)
    np.savez(out,u=U,w=W,words=words,loss=loss)
    xx=buildX(U,W)
    err=np.linalg.norm(xx.T@xx-V)
    print(out,'FP64 e2',err,flush=True)
    if drop:
        # Apply the same rank mask to the one-body rows.
        assess(out,bro,loss=loss)
    elif err<.02005:
        assess(out,bro)
    return err
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name())
    for arg in sys.argv[1:]:
        src,out,bro,drop,s,p,k=arg.split(':')
        trial(src,out,int(bro),int(drop),int(s),int(p),float(k))
