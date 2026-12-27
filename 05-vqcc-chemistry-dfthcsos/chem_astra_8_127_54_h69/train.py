# SPDX-License-Identifier: Apache-2.0
"""FeMoCo reverse-mode Givens QAT, with a preconditioned, graph-captured objective."""
import argparse, time
from pathlib import Path
import numpy as np
from chem import N, P, scale, i, j, step, pack, exact, problem, encode, decode, tree, factors
import torch as T
T.set_num_threads(1)
T.set_num_interop_threads(1)
T.backends.cuda.matmul.allow_tf32=False
D='cuda' if T.cuda.is_available() else 'cpu'
def cpu(x): return x.detach().cpu().double().numpy()
def arr(x): return T.as_tensor(x, device=D, dtype=T.float32)
def it(x): return T.as_tensor(x, device=D, dtype=T.long)
def chart(edges):
    # Compile a Givens tree into leaf paths for a single tensorized
    # reverse-mode gather/product. A constant 1 is the padding element.
    path=[[] for _ in range(N)]
    for k,(a,b) in enumerate(edges):
        path[b]=path[a]+[k+N-1]
        path[a].append(k)
    height=max(map(len,path))
    return np.array([p+[2*(N-1)]*(height-len(p)) for p in path])
def amplitude(t,edges):
    v=np.zeros((*t.shape[:-1],N)); v[...,0]=1.
    amp=np.empty_like(t)
    for k,(a,b) in enumerate(edges):
        amp[...,k]=v[...,a]
        v[...,b]=v[...,a]*np.sin(t[...,k])
        v[...,a]*=np.cos(t[...,k])
    return amp

class Objective:
    def __init__(self,G,t,w,edges,free,penalty,reg,ridge=2.e-5):
        self.edges=edges
        u=decode(t,edges)
        p=pack(u)
        x=w.transpose(0,2,1)@p
        # The block approximation to the W Hessian is (P P^T) x (X X^T).
        a,q=np.linalg.eigh(p@p.transpose(0,2,1))
        b,v=np.linalg.eigh(x@x.transpose(0,2,1))
        s=(np.maximum(a[...,None]*b[:,None,:],0.)+ridge)**(-.5)
        strength=np.sum((w@x)**2,axis=-1,keepdims=True)
        diag=2*strength*amplitude(t,edges)**2
        gain=free/np.sqrt(diag+np.maximum(1e-8,strength*.0003))
        self.diag=diag
        self.q,self.v,self.s=arr(q),arr(v),arr(s)
        self.t,self.w,self.gain=arr(t),arr(w),arr(gain)
        self.penalty,self.reg=penalty,reg
        self.coeff=arr(diag*free*.5*(step/np.pi)**2*penalty)
        self.joint=bool(free.any())
        self.h=G
        self.path=it(chart(edges))
        self.I,self.J,self.Sc=it(i),it(j),arr(scale)
        self.p=arr(p)
        self.z=T.zeros(w.size+int(self.joint)*t.size,device=D)
        self.graph=None
        if D=='cuda':
            s0=T.cuda.Stream()
            s0.wait_stream(T.cuda.current_stream())
            with T.cuda.stream(s0):
                for _ in range(3): self.raw()
            T.cuda.current_stream().wait_stream(s0)
            self.graph=T.cuda.CUDAGraph()
            with T.cuda.graph(self.graph,stream=s0):
                self.out=self.raw()
    def values(self,z):
        dw=z[:self.w.numel()].reshape(self.w.shape)
        w=self.w+self.q@(dw*self.s)@self.v.mT
        if self.joint:
            t=self.t+z[self.w.numel():].reshape(self.t.shape)*self.gain
        else: t=self.t
        return t,w
    def raw(self):
        z=self.z.detach().requires_grad_()
        t,w=self.values(z)
        if self.joint:
            ct=T.cat([T.cos(t),T.sin(t),T.ones_like(t[...,:1])],-1)
            # prod's general backward calls a data-dependent zero check,
            # which is not CUDA-graph safe. This product handles zero leaves.
            leaves=ct[...,self.path].unbind(-1)
            u=leaves[0]
            for other in leaves[1:]:
                u=u*other
            p=(u[...,self.I]*u[...,self.J])*self.Sc
        else: p=self.p
        x=(w.mT@p).reshape(-1,P)
        # Exact adjoint of the symmetric Gram residual, one backward GEMM.
        with T.no_grad():
            res=x.T@x-self.h
            base=.25*T.sum(res*res)
            g=x@res
        penalty=(self.coeff*T.sin(64*t).square()).sum() if self.penalty else z[0]*0.
        if self.reg: penalty=penalty+.25*self.reg*T.sum(T.sqrt(w.square()+1.e-9).sum(1).square())
        grad,=T.autograd.grad((x,penalty),z,(g,T.ones_like(penalty)))
        return T.stack([base+penalty.detach(),base]),grad
    def __call__(self,z):
        self.z.copy_(z)
        if self.graph:
            self.graph.replay()
            val,grad=self.out
        else: val,grad=self.raw()
        return val.tolist(),grad.clone()
    def fit(self,steps,m=10):
        z=self.z.clone()
        (val,f),g=self(z)
        S=T.zeros((m,len(z)),device=D); Y=T.zeros_like(S)
        R=T.zeros(m,device=D)
        def direction(g):
            v=-g
            al=[]
            for h in range(m-1,-1,-1):
                a=R[h]*T.dot(S[h],v)
                v=v-a*Y[h]
                al.append(a)
            gamma=1./(R[-1]*T.dot(Y[-1],Y[-1])).clamp(min=1.e-7)
            v=v*T.where(R[-1]>0,gamma,.5)
            for h,alpha in enumerate(reversed(al)):
                v=v+S[h]*(alpha-R[h]*T.dot(Y[h],v))
            return v,T.dot(g,v)
        static_g=g.clone()
        if D=='cuda':
            direction(static_g)
            graph=T.cuda.CUDAGraph()
            with T.cuda.graph(graph):pair=direction(static_g)
        for k in range(steps):
            if D=='cuda':
                static_g.copy_(g)
                graph.replay()
                zdir,desc=pair
            else: zdir,desc=direction(g)
            rate=1.
            desc=float(desc)
            if desc>=0:break
            for trial in range(15):
                (nv,nf),ng=self(z+rate*zdir)
                if nv<val+1e-4*rate*desc:break
                rate*=max(.05,min(.5,-.5*desc*rate/max(nv-val-desc*rate,1e-32)))
            else: break
            s=rate*zdir; y=ng-g; sy=T.dot(s,y)
            if float(sy)>1e-25:
                for B,value in ((S,s),(Y,y),(R,1./sy)):
                    B.copy_(B.roll(-1,0))
                    B[-1].copy_(value)
            z=z+s; g=ng; val=nv; f=nf
        t,w=self.values(z)
        return cpu(t),cpu(w),k+1,2*np.sqrt(f)
def start(r,b,c,source):
    if source and source!='public':
        d=np.load(source)
        e=d['edges'];w=d['w']
        t=d['t'] if 't' in d else encode(d['u'],e)
        if w.shape==(r,b,c):return t,w,e
    else:
        d=np.load('public.npz'); e=d['tree_edges']; w=d['W']
        t=d['angle_words'][N:].reshape(*w.shape[:2],N-1)*step
        if w.shape==(r,b,c):return t,w,e
    u=decode(t,e)
    x=w.transpose(0,2,1)@pack(u)
    if r<w.shape[0]:
        # Preserve dominant blocks. Project the surplus block(s) on each
        # retained frame and allocate new copy directions to their residual.
        keep=np.argsort(np.linalg.norm(x,axis=(1,2)))[::-1][:r].copy()
        t=t[keep]; w=w[keep]; u=u[keep]
        f=pack(u)
        rem=np.delete(x,keep,axis=0).reshape(-1,P)
        xt=x[keep].reshape(-1,P)
        # Joint ridge fit across the retained blocks.
        h=f.reshape(-1,P)
        left=np.linalg.solve(h@h.T+np.eye(r*b)*1e-4,h@rem.T).reshape(r,b,-1)
        w=np.concatenate([w,left],axis=2)
    if b!=w.shape[1]:
        assert b==w.shape[1]+1
        t=np.concatenate([t,np.roll(t[:,:1],1,0)],axis=1)
        w=np.concatenate([w,np.zeros_like(w[:,:1])],axis=1)
    if c>w.shape[2]:
        rng=np.random.default_rng(952)
        w=np.concatenate([w,rng.normal(size=(*w.shape[:2],c-w.shape[2]))*.0007],axis=2)
    if c<w.shape[2]:
        x=w.transpose(0,2,1)@pack(decode(t,e))
        _,v=np.linalg.eigh(x@x.transpose(0,2,1))
        w=w@v[:,:,-c:]
    return t,w,e

def train(r,b,c,source,out,cont=8,steps=180,qat=0,fix=2,reg=0.,seed=75):
    print('start',r,b,c,D,source,flush=True)
    t0=time.time()
    t,w,e=start(r,b,c,source)
    h=problem()['G']; G=arr(h)
    free=np.ones_like(t,dtype=bool)
    rng=np.random.default_rng(seed)
    def stage(label,pen,steps,reg):
        nonlocal t,w
        # Keep pinned angles on the exact integer lattice, including on restart.
        obj=Objective(G,t,w,e,free,pen,reg)
        tn,w,n,f=obj.fit(steps)
        t=np.where(free,tn,t)
        np.savez(out+'_'+label.split('.')[0]+'.npz',w=w,t=t,edges=e,free=free)
        print(label,'iters',n,'float e2 mHa',round(f*1000,6),'free',free.sum(),'lambda base',round(.25*(abs(w).sum(1)**2).sum(),2),'time',round(time.time()-t0,1),flush=True)
        return obj.diag
    for j in range(cont):
        diag=stage('cont.'+str(j),0.,steps,reg)
    for j in range(qat):
        # Anneal a barrier in diagonal Hessian units and lock a prescribed
        # fraction of the variables with the least displacement energy.
        ratio=(j+1)/qat
        diag=stage('qat.'+str(j),.0025*(1300**ratio),max(25,steps//3),reg)
        dist=np.abs(t/step-np.rint(t/step))
        keys=dist*(diag+1.e-15)**.025*(.94+.12*rng.random(t.shape))
        keys[~free]=np.inf
        n=free.sum()-round(t.size*(1.-ratio)**1.35)
        if n>0:
            free.ravel()[np.argpartition(keys.ravel(),n-1)[:n]]=False
            t[~free]=np.rint(t[~free]/step)*step
    if fix:
        t=np.rint(t/step)*step; free[:]=False
        for j in range(fix):stage('fix.'+str(j),0.,steps,reg)
    print('exact',exact(decode(t,e),w,h),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('r','b','c'):p.add_argument(k,type=int)
    p.add_argument('source');p.add_argument('out')
    for k,d in [('cont',8),('steps',180),('qat',0),('fix',2),('seed',75)]:p.add_argument('--'+k,type=int,default=d)
    p.add_argument('--reg',type=float,default=0.)
    train(**vars(p.parse_args()))
