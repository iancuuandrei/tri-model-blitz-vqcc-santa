# SPDX-License-Identifier: Apache-2.0
"""Nonnegative cone fit, initialized from the published numerical table only."""
from train import *
import sys,os,math
from chem import square
from pathlib import Path
class Positive(Objective):
    def __init__(self,G,v,w):
        w=np.maximum(w,1e-10)
        x=w.transpose(0,2,1)@pack(v)
        z2=((w@x)**2).sum(-1,keepdims=True)
        self.t,self.w=arr(v),arr(np.sqrt(w))
        self.ugain=arr((2*z2+np.max(z2)*2e-6)**-.5)
        self.wgain=arr((4*np.maximum(w,.0002)*((x**2).sum(-1)[:,None,:]+.0001))**-.5)
        self.z=T.zeros(w.size+v.size,device=D)
        self.I,self.J,self.Sc=it(i),it(j),arr(scale)
        self.h=G
        self.graph=None
        if D=='cuda':
            s0=T.cuda.Stream()
            s0.wait_stream(T.cuda.current_stream())
            with T.cuda.stream(s0):
                for _ in range(3):self.raw()
            T.cuda.current_stream().wait_stream(s0)
            self.graph=T.cuda.CUDAGraph()
            with T.cuda.graph(self.graph,stream=s0):self.out=self.raw()
    def values(self,z):
        n=self.w.numel()
        v=self.t+z[n:].reshape(self.t.shape)*self.ugain
        w=(self.w+z[:n].reshape(self.w.shape)*self.wgain)**2
        return T.nn.functional.normalize(v,dim=2),w
    def raw(self):
        z=self.z.detach().requires_grad_()
        v,w=self.values(z)
        p=v[...,self.I]*v[...,self.J]*self.Sc
        x=(w.mT@p).reshape(-1,P)
        with T.no_grad():
            res=x.T@x-self.h
            base=.25*T.sum(res*res)
            g=x@res
        grad,=T.autograd.grad(x,z,g)
        return T.stack([base,base]),grad

def remap(v,w,r,c,h):
    """Compress whole groups by replacing weak squares or giving them to other groups."""
    b=v.shape[1];old=len(v);p=pack(v);x=w.transpose(0,2,1)@p
    if r<old:
        z=x.reshape(-1,P)
        E=h-z.T@z
        scores=((x@x.transpose(0,2,1))**2).sum((1,2))+2*((x@E)*x).sum((1,2))
        keep=np.sort(np.argsort(-scores)[:r])
        rem=np.delete(x,keep,axis=0).reshape(-1,P)
        v,w,x,p=v[keep],w[keep],x[keep],p[keep]
    else: rem=np.empty((0,P))
    if w.shape[-1]>c:
        y=(x*x).sum(-1)
        keep=np.sort(np.argsort(-y,axis=1)[:,:c],axis=1)
        w=np.take_along_axis(w,keep[:,None,:],axis=2)
    if w.shape[-1]<c:
        n=c-w.shape[-1]; rng=np.random.default_rng(8554)
        add=rng.uniform(.00002,.0003,(r,b,n))
        if len(rem):
            # Nonnegative projected solves for the displaced squares in each remaining frame.
            y=p@rem.T;g=p@p.transpose(0,2,1);a=np.zeros_like(y)
            lr=1./np.linalg.eigvalsh(g)[:,-1,None,None]
            for _ in range(35):a=np.maximum(0,a+lr*(y-g@a))
            profit=np.sum(a*(2*y-g@a),axis=1)
            filled=np.zeros(r,int)
            for k in np.argsort(-profit.max(0)):
                z=np.argmax(np.where(filled<n,profit[:,k],-1))
                if filled[z]==n:break
                add[z,:,filled[z]]+=a[z,:,k]
                filled[z]+=1
        else:
            for k in range(n):
                y=w[:,:,k].copy()
                w[:,:,k]=.84*y
                add[:,:,k]+=.54*y
        w=np.concatenate([w,add],axis=2)
    # Exact least-squares common scale.
    x=factors(v,w)
    w*=np.sqrt(np.sum((x@h)*x)/np.sum((x@x.T)**2))
    return v,w
def fit(r,c,ref,src,loops,steps,name):
    st=time.time()
    if not src:
        d=np.load('control.npz');v=d['U'];w=abs(d['W'])
    else:
        d=np.load(src);v=d['v'];w=d['w']
    v,w=remap(v,w,r,c,ref)
    print(name,'start',1000*exact(v,w,ref),w.shape,flush=True)
    gh=arr(ref)
    for k in range(loops):
        obj=Positive(gh,v,w)
        v,w,n,err=obj.fit(steps,13)
        v/=np.linalg.norm(v,axis=-1,keepdims=True)
        del obj
        if k%4==3 or k==loops-1:
            np.savez(name+'.npz',v=v,w=w)
        print(name,k,n,round(1000*err,6),round(.25*(w.sum(1)**2).sum(),3),round(time.time()-st,2),flush=True)
    print('float64',name,1000*exact(v,w,ref),flush=True)
if __name__=='__main__':
    T.cuda.set_per_process_memory_fraction(.29)
    h=problem()['G']
    print(D,T.cuda.get_device_name(0))
    if len(sys.argv)>1:
        r,c,n,m=map(int,sys.argv[1:5]);fit(r,c,h,None if sys.argv[5]=='-' else sys.argv[5],n,m,sys.argv[6])
    else:
        fit(8,54,h,None,23,280,'cone54')
        for c in [56,52,55,53,62]:
            fit(7 if c==62 else 8,c,h,'cone54.npz',10 if c==62 else 5,220,'cone'+str(c))

