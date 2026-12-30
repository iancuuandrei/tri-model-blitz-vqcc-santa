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
class Continuation:
    def __init__(self,p,u,w,cone=False,beta=1e-6,eps=1e-4,mem=18):
        self.p=p
        self.cone=cone
        self.beta,self.eps=gpu(0. if cone else beta),eps
        self.r,self.b,self.c=r,b,c=w.shape
        self.k=r*c
        self.nu=r*b*N
        self.x=self.join(gpu(u),gpu(np.sqrt(np.abs(w))) if cone else gpu(w))
        self.z=self.x.clone()
        self.g,self.step,self.origin=[t.zeros_like(self.x) for _ in range(3)]
        self.alpha=gpu(1.)
        self.hist=History(len(self.x),mem)
        self.u_metric=t.empty((r*b,r*b) if not cone else (r,b,1),device='cuda',dtype=t.float32)
        self.w_metric=t.empty((r,b,c),device='cuda',dtype=t.float64)
        self.l=gpu(np.zeros((r,b,b)))
        self.h=gpu(np.zeros((r,c,c)))
        self.graphs={}
        self.e0=t.empty_like(p.M,dtype=t.float32)
        self.y0=t.empty((r,c,D),device='cuda',dtype=t.float32)
        self.p0=t.empty((r,b,D),device='cuda',dtype=t.float32)
        self.target=p.M if cone else p.target
        self.it=self.calls=self.back=self.anchors=0
        self.max_drift=0.
    def split(self,v):
        return v[:self.nu].view(self.r,self.b,N),v[self.nu:].view(self.r,self.b,self.c)
    def join(self,a,b):return t.cat((a.flatten(),b.flatten()))
    def weights(self,q):return q.square() if self.cone else q
    def state(self):
        u,q=self.split(self.x)
        return cpu(u),cpu(self.weights(q))
    def anchor(self):
        u,q=self.split(self.x)
        p=self.p.project(u)
        W=self.weights(q)
        y=W.mT@p
        flat=y.view(-1,D)
        e=t.addmm(self.target,flat.T,flat,beta=-1.)
        self.p0.copy_(p)
        self.y0.copy_(y)
        self.e0.copy_(e)
        self.origin.copy_(self.x)
        self.anchors+=1
        return float(t.linalg.norm(e))*1000
    def metric(self):
        u,q=self.split(self.x)
        w=self.weights(q)
        k=(u@u.mT).square()
        h=w.mT@k@w
        if self.cone:
            a=2*((w@h)*w).sum(-1,True)
            b=4*w*h.diagonal(dim1=-2,dim2=-1)[:,None,:]
            self.u_metric.copy_(1/(a+.006*a.mean().clamp_min(1.e-14)))
            self.w_metric.copy_(1/(b+.006*b.mean().clamp_min(1.e-14)))
        else:
            y=w.float().mT@self.p.project(u.float()).float()
            g=(w.float()@y).flatten(0,1)
            v=u.float().flatten(0,1)
            m=2*(v@v.T)*(g@g.T)
            d=m.diagonal()
            d.add_(.008*d+.00012*d.mean().clamp_min(1e-12))
            self.u_metric.copy_(t.linalg.inv_ex(m)[0])
            dk,uk=np.linalg.eigh(cpu(k))
            dh,uh=np.linalg.eigh(cpu(h))
            self.l.copy_(gpu(uk))
            self.h.copy_(gpu(uh))
            lift=.002 if self.it<900 else .00065
            self.w_metric.copy_(gpu(1./(np.maximum(dk,0)[:,:,None]*np.maximum(dh,0)[:,None,:]+lift)))
    def pre(self,x):
        a,b=self.split(x)
        if self.cone:return self.join(a*self.u_metric,b*self.w_metric)
        l,h=self.l,self.h
        ap=(self.u_metric@a.float().reshape(-1,N)).view_as(a).double()
        bp=l@((l.mT@b@h)*self.w_metric)@h.mT
        return self.join(ap,bp)
    def fg(self):
        p=self.p
        u,q=self.split(self.z)
        u0,q0=self.split(self.origin)
        w,w0=self.weights(q),self.weights(q0)
        # Exact midpoint identity for the projector difference, cast after
        # subtracting U and W so nearly converged updates remain resolvable.
        dp=p.k('diff',((u+u0)*.5).float(),(u-u0).float(),p.ij,t.empty_like(self.p0))
        proj=self.p0+dp
        dy=t.baddbmm((w-w0).float().mT@proj,w0.float().mT,dp)
        delta=dy.view(-1,D).T@(self.y0+.5*dy).view(-1,D)
        e=(delta+delta.T)+self.e0
        err=t.sum(e.square(),dtype=t.float64)
        y=self.y0+dy
        g=(y.view(-1,D)@e).view_as(y)
        gw=(proj@g.mT).double()
        gu=p.k('adj',u.float(),(w.float()@g).contiguous(),p.sym,t.empty_like(u,dtype=t.float32))
        if self.cone:
            gw*=2*q
            tax=t.zeros_like(err)
        else:
            soft=t.sqrt(w*w+self.eps**2)
            norm=soft.sum(1)
            mass=w.sum(1)
            tax=.5*((norm+mass)*(norm-mass)).sum()
            gw+=self.beta*(norm[:,None,:]*w/soft-mass[:,None,:])
        return t.stack((.25*err+self.beta*tax,1000*err.sqrt(),(dy*dy).sum(),tax)),self.join(tangent(u,gu.double()),gw)
    def direction(self):
        a,b=self.split(self.hist.apply(self.g,self.pre))
        self.step.copy_(self.join(tangent(self.split(self.x)[0],a),b))
        return self.step@self.g
    def trial(self):
        u,w=self.split(self.x-self.alpha*self.step)
        self.z.copy_(self.join(unit(u),w))
        return self.fg()
    def commit(self):
        val=self.hist.insert(self.z-self.x,self.ng-self.g,self.pre)
        self.x.copy_(self.z)
        self.g.copy_(self.ng)
        return val
    def call(self,op):
        name=op.__name__
        if name not in self.graphs:
            stream=t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                if name!='commit':
                    for _ in range(2):op()
            t.cuda.current_stream().wait_stream(stream)
            graph=t.cuda.CUDAGraph()
            with t.cuda.graph(graph,stream=stream):out=op()
            self.graphs[name]=graph,out
        graph,out=self.graphs[name]
        graph.replay()
        return out
    def refresh(self):
        exact=self.anchor()
        self.z.copy_(self.x)
        info,g=self.call(self.fg)
        self.g.copy_(g)
        self.info=cpu(info)
        return exact
    def solve(self,seconds,tag,limit=500000):
        zero=nextlog=clock()
        self.metric()
        self.refresh()
        self.ng=t.zeros_like(self.g)
        last=0
        next_save=zero+95
        while self.it<limit and clock()-zero<seconds:
            if self.it and self.it%140==0:self.metric()
            slope=float(self.call(self.direction))
            if not math.isfinite(slope) or slope<=0:
                self.hist.clear()
                slope=float(self.call(self.direction))
                if not slope>0:break
            step=1.
            for j in range(18):
                self.alpha.fill_(step)
                info,g=self.call(self.trial)
                trial=cpu(info)
                self.calls+=1
                if trial[0]<=self.info[0]-1.e-4*step*slope:break
                step*=.5
                self.back+=1
            else:
                self.hist.clear()
                self.refresh()
                if self.it==last:break
                last=self.it
                continue
            self.ng.copy_(g)
            if float(self.call(self.commit))<=0:self.hist.clear()
            self.it+=1
            self.info=trial
            if self.info[2]>.0006 or self.it%200==0:
                old=self.info[1]
                self.max_drift=max(self.max_drift,abs(old-self.refresh()))
            if clock()>next_save and getattr(self,'monitor',False):
                self.p.snap(*self.state(),tag,elapsed=clock()-zero,steps=self.it,beta=float(self.beta))
                next_save=clock()+95
            if clock()>nextlog:
                log('bfgs',tag=tag,i=self.it,elapsed=clock()-zero,calls=self.calls,anchors=self.anchors,
                    fit=self.info[1],tax=self.info[3],drift=self.max_drift,**stats())
                nextlog=clock()+30
        log('bfgs_end',tag=tag,i=self.it,elapsed=clock()-zero,calls=self.calls,anchors=self.anchors,
            fit=self.anchor(),tax=self.info[3],drift=self.max_drift,**stats())
        return self.state()
def continuation(p,u,w,seconds,tag,cone=False,beta=1e-6,eps=1e-4,limit=500000):
    job=Continuation(p,u,w,cone,beta,eps)
    u,w=job.solve(seconds,tag,limit)
    del job
    flush()
    return u,w




