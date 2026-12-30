# Modified #164: masked guide curvature, Schur rounding and exact BCD relocks.
# Modified for #113 portable execution. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Direct CUDA progressive locking. No device graph capture or replay."""
from topology import *
from native import Native
from continuation import History
class Chart:
    def __init__(self,ed):
        self.ed=ed
        self.native=Native()
        self.edges=gpu(ed,t.int32)
        depth=np.zeros(76,int)
        levels=[]
        for a,b in ed:
            levels.append(depth[a])
            depth[a]=depth[b]=depth[a]+1
        self.levels=gpu(levels,t.int32)
        self.depth=int(max(levels)+1)
    def forward(self,th):
        x=th.new_empty((len(th),N))
        aux=[t.empty_like(th) for _ in range(3)]
        self.native('chart',(len(th),1),(96,1),th,self.edges,self.levels,x,*aux,self.depth)
        return x,aux
    def backward(self,g,aux):
        out=t.empty_like(aux[0])
        self.native('chart_pull',(len(g),1),(96,1),g.contiguous(),self.edges,self.levels,*aux,out,self.depth)
        return out
class StageLM(LM):
    """Global matrix-free projected GN using the #104 masked angle JVP in
    normalized tangent coordinates and #105's factor-space normal product."""
    def __init__(self,job,cg=60,mu=.0004):
        th,w=job.split(job.x)
        self.chart=job.chart
        self.th=th.clone()
        u,_=self.chart.forward(th)
        super().__init__(job.p,u.view(job.r,job.b,N),w,mu,job.beta,cg)
        self.active=job.active
        self.guide=job.guide.clone()
        self.period,self.offset=job.period,job.offset
        self.eps=job.eps
        self.gap_strength=0.
        self.lam_penalty=0.
    def project(self,h):
        return (self.Proj@h.view(-1,N,1)).view_as(h)
    def penalty(self,x):
        return (self.guide*self.period**2*(64*(x-self.offset)/self.period).sin().square()).sum()/4096
    def linearize(self):
        super().linearize()
        amp=self.chart.forward(self.th)[1][0]
        self.inv=t.where(self.active & (amp.abs()>1.e-7),amp.reciprocal(),0.)
        self.T=basis(self.th,self.chart.ed)*self.inv.ne(0)[:,:,None]
        self.Proj=(self.T.mT@self.T).float()
        g,_=self.split(self.grad)
        # dtheta = diag(1/amp) T du. Curvature of sin^2(64 th)/4096 is
        # 2 cos(128 th). Shift only the negative eigenvalues for PSD PCG.
        self.loss+=float(self.penalty(self.th))
        phase=128*(self.th-self.offset)/self.period
        gg=self.inv*self.guide*self.period*phase.sin()/64
        g.copy_(self.project(g.float()).double()+(self.T.mT@gg[...,None]).view_as(g))
        exact=2*self.inv.square()*self.guide*phase.cos()
        self.guide_H=(self.T.mT@(exact.clamp_min(0)[...,None]*self.T)).float()
    def normal(self,v):
        h=super().normal(v)
        du,dw=self.split(h)
        z,_=self.split(v)
        curvature=(self.guide_H@z.view(-1,N,1)).view_as(du)
        return self.join(self.project(du)+curvature,dw)
    def pre(self,v):
        h=super().pre(v)
        du,dw=self.split(h)
        return self.join(self.project(du),dw)
    def step(self):
        if not getattr(self,'ready',False):self.linearize()
        h=self.solve()
        u,w=self.split(h)
        dt=(self.T@u.reshape(-1,N,1)).squeeze(-1)*self.inv
        dt.clamp_(-.18,.18)
        lin=-float(self.grad@h)
        pred=.5*(lin+float((self.Hu*u.square()).sum()+((self.Hw-self.curv)*w.square()).sum()))
        frac=1.
        for _ in range(8):
            th=self.th+frac*dt
            un=self.chart.forward(th)[0].view_as(self.u)
            wn=self.w+frac*w
            loss=float(self.point(un,wn)[0]+self.penalty(th))
            ratio=(self.loss-loss)/max(1e-30,frac*(lin+frac*(pred-lin)))
            if math.isfinite(loss) and ratio>.002 and loss<self.loss:
                self.th,self.u,self.w=th,un,wn
                self.ready=False
                self.mu=max(1e-7,self.mu*(.6 if ratio>.8 else 1.6 if ratio<.25 else 1))
                self.accepted+=1
                return True
            frac*=.5
        self.mu*=6
        return False

class Lock:
    def __init__(self,p,ed,u,w,beta=2.e-7):
        self.p=p
        self.r,self.b,self.c=r,b,c=w.shape
        self.k=r*c
        self.n=r*b
        self.chart=Chart(ed)
        self.nu=self.n*75
        self.x=self.join(gpu(angles(u.reshape(-1,N),ed)),gpu(w))
        self.hist=History(len(self.x),18)
        self.active=t.ones((self.n,75),device='cuda',dtype=t.bool)
        self.guide=t.zeros_like(self.active,dtype=t.float64)
        self.beta=beta
        self.eps=1.e-4
        self.anchors=self.evals=self.it=self.lm=0
        self.h=None
        self.residual=t.zeros_like(self.guide)
        self.flips=self.refresh_count=0
        self.period,self.offset=1.,0.
        self.gentle=False
    def join(self,a,b):return t.cat([a.flatten(),b.flatten()])
    def split(self,z):
        return z[:self.nu].view(-1,75),z[self.nu:].view(self.r,self.b,self.c)
    def state(self):
        th,w=self.split(self.x)
        return cpu(th),cpu(w)
    def anchor(self):
        th,w=self.split(self.x)
        u,aux=self.chart.forward(th)
        self.amp=aux[0]
        self.w0=w
        self.u0=u.view(self.r,self.b,N)
        proj=self.p.project(self.u0)
        self.p0=proj.float()
        y=(w.mT@proj).reshape(-1,D)
        self.y0=y.float()
        self.e0=t.addmm(self.p.target,y.T,y,beta=-1.)
        self.anchors+=1
        return 1000*float(t.linalg.norm(self.e0))
    def metric(self):
        u,w=self.u0,self.w0
        K=(u@u.mT).square()
        G=w.mT@K@w
        mass=((w@G)*w).sum(-1).reshape(-1,1)
        h=mass*self.amp.square()
        self.diag=.5*self.active/h.clamp_min(1.e-8*h.max().clamp_min(1e-12))
        l,vl=np.linalg.eigh(cpu(K))
        g,vg=np.linalg.eigh(cpu(G))
        self.l,self.g=gpu(vl),gpu(vg)
        self.wdiag=gpu(1/(l.clip(0)[:,:,None]*g.clip(0)[:,None,:]+.00065))
    def pre(self,v):
        a,b=self.split(v)
        return self.join(self.diag*a,self.l@((self.l.mT@b@self.g)*self.wdiag)@self.g.mT)
    def fg(self,z):
        self.evals+=1
        th,w=self.split(z)
        p=self.p
        u,aux=self.chart.forward(th)
        u=u.view_as(self.u0)
        dp=p.k('diff',((u+self.u0)*.5).float(),(u-self.u0).float(),p.ij,t.empty_like(self.p0))
        proj=self.p0+dp
        dy=t.baddbmm((w-self.w0).float().mT@proj,self.w0.float().mT,dp).view(-1,D)
        delta=dy.T@(self.y0+.5*dy)
        e=t.empty_like(delta)
        s=(D+31)//32
        blocks=t.empty(s*s,device='cuda',dtype=t.float64)
        self.chart.native('anchor_residual',(s,s),(32,8),self.e0,delta,e,blocks)
        err=blocks.sum()
        g=((self.y0+dy)@e).view(self.r,self.c,D)
        gw=(proj@g.mT).double()
        gu=p.k('adj',u.float(),(w.float()@g).contiguous(),p.sym,t.empty_like(u,dtype=t.float32))
        soft=(w*w+self.eps**2).sqrt()
        norm=soft.sum(1)
        mass=w.sum(1)
        tax=.5*((norm+mass)*(norm-mass)).sum()
        gw+=self.beta*(norm[:,None,:]*w/soft-mass[:,None,:])
        gt=self.chart.backward(gu.double().view(-1,N),aux)
        phase=64*(th-self.offset)/self.period
        f=.25*err+self.beta*tax+(self.guide*self.period**2*phase.sin().square()).sum()/4096
        gt=(gt+self.guide*self.period*(2*phase).sin()/64)*self.active
        return f,self.join(gt,gw)
    def solve(self,steps):
        self.hist.clear()
        self.anchor()
        self.metric()
        val,g=self.fg(self.x)
        f=float(val)
        for k in range(steps):
            direction=self.hist.apply(g,self.pre)
            slope=float(direction@g)
            if not math.isfinite(slope) or slope<=0:
                self.hist.clear()
                direction=self.pre(g)
                slope=float(direction@g)
            a=1.
            for j in range(16):
                z=self.x-a*direction
                cost,ng=self.fg(z)
                new=float(cost)
                if new<f-.0001*a*slope:break
                a*=.5
            else:break
            if float(self.hist.insert(z-self.x,ng-g,self.pre))<=0:self.hist.clear()
            self.x,f,g=z,new,ng
            self.it+=1
            if k%160==159:
                self.anchor()
                self.metric()
                val,g=self.fg(self.x)
                f=float(val)
        return k
    def prices(self):
        # Gradient of the residual itself, without the sinusoidal attraction.
        # The Schur implementation returns 2*g2*||P_perp dP||^2. The loss is
        # one quarter of squared Frobenius error, so its Hessian is half that.
        th,w=self.split(self.x)
        self.anchor()
        u,aux=self.chart.forward(th)
        self.h=stiffness(th,w,self.chart.ed,u,aux[0])*.5
        a=(self.y0@self.e0.float()).view(self.r,self.c,D)
        gu=self.p.k('adj',self.u0.float(),(w.float()@a).contiguous(),
                    self.p.sym,t.empty_like(self.u0,dtype=t.float32))
        grad=self.chart.backward(gu.double().view(-1,N),aux)
        self.refresh_count+=1
        return grad,self.h
    def lock(self,target,j):
        th,w=self.split(self.x)
        grad,h=self.prices()
        v=(th-self.offset)/(STEP*self.period)
        lo=v.floor()
        hi=v.ceil()
        if self.gentle:
            lower=((-32-self.offset/STEP)/self.period).ceil()
            upper=((31-self.offset/STEP)/self.period).floor()
            lo,hi=lo.clamp(lower,upper),hi.clamp(lower,upper)
        def cost(q):
            d=q*(STEP*self.period)+self.offset-th
            return grad*d+.5*h*d.square()
        cl,ch=cost(lo),cost(hi)
        q=t.where(cl<=ch,lo,hi)
        # Exact integers have coincident floor/ceil and highest confidence.
        conf=t.where(hi==lo,1.,(ch-cl).abs()/(.5*(STEP*self.period)**2*h+1e-30))
        priority=(h*(.025+conf.clamp_max(1)).pow(.67)).masked_fill(~self.active,-1)
        more=target-(self.nu-int(self.active.sum()))
        vals,ix=t.topk(priority.flatten(),more,sorted=False)
        assert more>0 and float(vals.min())>=0.
        delta=q*(STEP*self.period)+self.offset-th
        self.residual.view(-1)[ix]=((grad*delta).abs()+.5*h*delta.square()).view(-1)[ix]
        self.flips+=int((q!=v.round()).view(-1)[ix].sum())
        self.active.view(-1)[ix]=False
        th.view(-1)[ix]=(q*(STEP*self.period)+self.offset).view(-1)[ix]
        rate=min(.078,max(.00045,.004*(target/self.nu/.02)**.74))
        self.guide=.5*rate*h*(h/(h+vals.min().clamp_min(1.e-20)))**3*self.active
    def bcd(self,sweeps):
        th,w=self.state()
        U=dm.reconstruct_u_vectors(th/np.pi,self.chart.ed).reshape(self.r,self.b,N)
        best=covariance(U,w,self.c,self.p.target,sweeps)
        self.x=self.join(gpu(th),gpu(best))
    def reopen(self,frac):
        assert not bool(self.active.any()) and .15<=frac<=.20
        ix=t.topk(self.residual.flatten(),round(frac*self.nu),sorted=False).indices
        self.active.view(-1)[ix]=True
        self.guide.zero_()
        self.bcd(8)
        self.polish(4,96)
        self.solve(240)
    def cycle(self,tag,cycle,stages,steps,partial=None):
        zero=clock()
        n=int(self.active.sum()) if not partial else partial[1]
        self.start_free=n
        assert n>=stages and stages>=4
        # Spend most steps on the first, stiffest directions.
        counts=np.rint(np.geomspace(15 if cycle==1 else 90,n,stages)).astype(int)
        for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
        assert counts[-1]==n
        self.flips=self.refresh_count=0
        if partial:self.flips,self.refresh_count=partial[2],partial[0]
        for j,count in enumerate(counts,1):
            if partial and j<=partial[0]:continue
            target=int(count)+self.nu-n
            self.lock(target,j)
            budget=steps if count<n*.12 else int(.85*steps)
            self.solve(budget if j<stages else 280)
            if j in {1,stages//5,2*stages//5,3*stages//5,4*stages//5,stages-1}:
                self.polish(4 if cycle==1 else 2,76)
            assert int(self.active.sum())==n-count
            if j%10==0 or j in (1,stages):
                if j<stages:self.checkpoint(tag,j)
                log('locking',tag=tag,cycle=cycle,j=j,stages=stages,locked=target,
                    flips=self.flips,schur=self.refresh_count,it=self.it,lm=self.lm,
                    elapsed=clock()-zero,tilted_mHa=self.anchor(),**stats())
        assert self.refresh_count==stages
        self.bcd(10)
        self.checkpoint(tag,stages)
    def polish(self,count,cg):
        lm=StageLM(self,cg)
        for _ in range(count):lm.step()
        self.x=self.join(lm.th,lm.w)
        self.lm+=lm.accepted
    def measure(self):
        th,w=self.state()
        U=dm.reconstruct_u_vectors(th/np.pi,self.chart.ed).reshape(self.r,self.b,N)
        wc,o,m=self.p.chem.correct(U,w,iterations=300,spin=45)
        return dict(e2=self.p.error(gpu(U),gpu(wc)),raw=self.p.error(gpu(U),gpu(w)),**m)
    def checkpoint(self,name,j):
        th,w=self.state()
        active=cpu(self.active)
        assert np.max(abs((th/STEP-np.rint(th/STEP))[~active]),initial=0.)<2e-10
        path=ROOT/'runs'/name
        tmp=path.with_suffix('.tmp.npz')
        np.savez(tmp,theta=th,w=w,active=active,edges=self.chart.ed,stage=j,residual=cpu(self.residual),beta=self.beta,guide=cpu(self.guide),start_free=self.start_free,flips=self.flips)
        tmp.replace(path.with_suffix('.npz'))