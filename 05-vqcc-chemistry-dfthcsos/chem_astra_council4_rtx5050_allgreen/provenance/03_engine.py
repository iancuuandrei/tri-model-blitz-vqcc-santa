
class Engine:
    """Static workspace for one layout. One FP64 anchor, two chart modes."""
    def __init__(self,raw,tie,edges,c,native,log):
        self.raw,self.tie,self.edges,self.native,self.log = raw,tie,edges,native,log
        self.r,self.c,self.n = r,c,n = len(tie),c,int(tie.max())+1
        self.k,self.physical=r*c,r*B
        self.ties=gpu(tie.ravel(),t.int32)
        self.index=self.ties.long()
        self.private=n==self.physical
        rev=np.full((n,4),-1,dtype=np.int32)
        for i,v in enumerate(tie.ravel()):
            rev[v,np.flatnonzero(rev[v]<0)[0]]=i
        self.rev=gpu(rev,t.int32)
        sym=np.empty((N,N),np.int32)
        sym[I,J]=sym[J,I]=np.arange(D)
        self.sym=gpu(sym,t.int32)
        self.ij=gpu(np.stack([I,J]),t.int32)
        self.i,self.j,self.sc=gpu(I,t.long),gpu(J,t.long),gpu(SC)
        self.dep=gpu(splitmass(edges).sum(0))
        lev,occupied=[],np.zeros(N,dtype=np.int32)
        for a,b in edges:
            lev.append(int(occupied[a]))
            occupied[a]=occupied[b]=occupied[a]+1
        self.levels=gpu(lev,t.int32)
        self.depth=int(max(lev)+1)
        self.ed=gpu(edges,t.int32)
        self.target=gpu(raw.target)
        self.u0=t.empty((n,N),device="cuda",dtype=F64)
        self.w0=t.empty((r,B,c),device="cuda",dtype=F64)
        self.y0=t.empty((r*c,D),device="cuda",dtype=F32)
        self.e0=t.empty_like(self.target)
        self.hinge=t.zeros_like(self.w0)
        self.offset=t.zeros((),device="cuda",dtype=F64)
        self.beta=gpu(BETA)
        self.gamma=gpu(GAMMA)
        self.mode=None
        self.calls=self.accepted=self.anchors=self.backtracks=0
        self.age=0
        self.next_dual=500
        self.dual=raw.d.copy()
        self.drift=0.
        self.gmax=0.
        self.graphs={}
        self.kron_kl=t.empty((r,B,B),device="cuda",dtype=F64)
        self.kron_gr=t.empty((r,c,c),device="cuda",dtype=F64)
        self.kron_gain=t.empty_like(self.w0)

    def setmode(self,chart):
        if self.mode==chart:
            return
        self.graphs.clear()
        self.mode=chart
        self.width=N-1 if chart else N
        self.nu=self.n*self.width
        self.nw=self.w0.numel()
        self.x=t.zeros(self.nu+self.nw,device="cuda",dtype=F64)
        self.trial=t.empty_like(self.x)
        self.free=t.ones((self.n,self.width),device="cuda",dtype=t.bool)
        self.grad=t.zeros_like(self.x)
        self.diag=t.ones_like(self.free,dtype=F64)
        self.hist_s=t.zeros((15,len(self.x)),device="cuda",dtype=F32)
        self.hist_y=t.zeros_like(self.hist_s)
        self.ri=t.zeros((15,15),device="cuda",dtype=F64)
        self.scale=gpu(1.)
        self.alpha=gpu(1.)
        self.direction=t.zeros_like(self.x)
        self.memory=0

    def split(self,x):
        return x[:self.nu].view(self.n,self.width),x[self.nu:].view_as(self.w0)

    def join(self,a,b):
        return t.cat([a.flatten(),b.flatten()])

    def state(self):
        a,b=self.split(self.x)
        return cpu(a),cpu(b)

    def chart(self,th):
        u=t.empty_like(self.u0)
        amp,cs,sn=(t.empty_like(th) for _ in range(3))
        self.native("chart",(self.n,1),(96,1),th,self.ed,self.levels,u,amp,cs,sn,self.depth)
        return u,amp,cs,sn

    def physical_u(self,x):
        a,_=self.split(x)
        return self.chart(a)[0] if self.mode else a

    def exact(self,x):
        u=self.physical_u(x)
        _,w=self.split(x)
        p=((u.index_select(1,self.i)*u.index_select(1,self.j))*self.sc)
        if not self.private:
            p=p.index_select(0,self.index)
        y=(w.mT@p.view(self.r,B,D)).view(self.k,D)
        e=t.addmm(self.target,y.T,y,beta=-1.)
        return u,w,y,e

    def full(self,x):
        u,w,y,e=self.exact(x)
        a=(w@y.view(self.r,self.c,D)).view(-1,D)
        if not self.private:
            z=t.zeros((self.n,D),device="cuda",dtype=F64)
            for i,idx in enumerate(self.index.view(self.r,B)):
                z.index_add_(0,idx,a.view(self.r,B,D)[i])
            a=z
        flat=t.dot((a*a).sum(1),(u*u)@self.dep)
        ell=(w*w+1e-8).sqrt().sum(1)
        tax=.5*(ell.square()-w.sum(1).square()).sum()
        err=e.square().sum()
        f=.25*err+self.gamma*flat+self.beta*tax+(self.hinge*w).sum()+self.offset
        return float(f),float(err.sqrt()*1000)

    def anchor(self):
        u,w,y,e=self.exact(self.x)
        self.u0.copy_(u)
        self.w0.copy_(w)
        self.y0.copy_(y)
        self.e0.copy_(e)
        self.limit=.02**2*float(y.square().sum())
        self.anchors+=1
        self.age=0
        return float(e.square().sum().sqrt()*1000)

    def gather(self,v):
        if not self.private:
            v=v.index_select(0,self.index)
        return v.view(self.r,B,D)

    def scatter(self,a):
        if self.private:
            return a.view(self.n,D)
        out=t.empty((self.n,D),device="cuda",dtype=F32)
        self.native("reduce_rows",((D+255)//256,self.n),(256,1),a,self.rev,out)
        return out

    def fg(self):
        th,w=self.split(self.trial)
        if self.mode:
            u,amp,cs,sn=self.chart(th)
        else:
            u=th
            amp=t.ones_like(u)
        wf=w.float()
        p=t.empty((self.r,B,D),device="cuda",dtype=F32)
        dp=t.empty_like(p)
        self.native("products",((D+255)//256,self.physical),(256,1),
                    u,self.u0,self.ties,self.ij,p,dp,self.physical)
        # delta Y = delta W' P + W0' delta P. Each difference is formed
        # before rounding, avoiding subtraction of two rounded dot products.
        dy=t.baddbmm((w-self.w0).float().mT@p,self.w0.float().mT,dp).view(self.k,D)
        x=dy.T@(self.y0+.5*dy)
        e=t.empty_like(x)
        s=(D+31)//32
        blocks=t.empty(s*s,device="cuda",dtype=F64)
        self.native("anchor_residual",(s,s),(32,8),self.e0,x,e,blocks)
        err=blocks.sum()
        y=self.y0+dy
        gy=(y@e).view(self.r,self.c,D)
        yy=y.view(self.r,self.c,D)
        a=self.scatter(wf@yy)
        mu=(a*a).sum(1,dtype=F64)
        if not self.mode:
            mass=(u*u)@self.dep
            ga=self.gather(a*(2*self.gamma*mass[:,None]).float())
            gy=t.baddbmm(gy,wf.mT,ga)
            gw=t.baddbmm(ga@yy.mT,p,gy.mT).double()
            flat=t.dot(mu,mass)
        else:
            gw=(p@gy.mT).double()
            flat=t.zeros_like(err)
        gz=wf@gy
        gu=t.empty_like(u)
        self.native("pull",(self.n,N),(32,1),u,gz,self.sym,self.rev,gu,self.n)
        if self.mode:
            g=t.empty_like(th)
            self.native("chart_pull",(self.n,1),(96,1),gu,self.ed,self.levels,amp,cs,sn,g,self.depth)
            g*=self.free
        else:
            gu+=2*self.gamma*mu[:,None]*self.dep*u
            g=gu-u*(u*gu).sum(1,keepdim=True)
        aabs=(w*w+1.e-8).sqrt()
        ell,sg=aabs.sum(1),w.sum(1)
        tax=.5*(ell.square()-sg.square()).sum()
        gw+=self.beta*(ell[:,None,:]*(w/aabs)-sg[:,None,:])+self.hinge
        f=.25*err+self.beta*tax+self.gamma*flat+(self.hinge*w).sum()+self.offset
        info=t.stack([f,1000*err.sqrt(),(dy*dy).sum(dtype=F64),flat,tax])
        return info,self.join(g,gw),mu[:,None]*amp.square()

    def graph(self,name,fn):
        if name not in self.graphs:
            stream=t.cuda.Stream()
            stream.wait_stream(t.cuda.current_stream())
            with t.cuda.stream(stream):
                for _ in range(3):
                    fn()
            t.cuda.current_stream().wait_stream(stream)
            graph=t.cuda.CUDAGraph()
            with t.cuda.graph(graph,stream=stream):
                out=fn()
            self.graphs[name]=graph,out
        graph,out=self.graphs[name]
        graph.replay()
        return out

    def eval(self):
        self.calls+=1
        data,g,d=self.graph("fg",self.fg)
        return cpu(data),g,d

    def refresh_metric(self,d):
        # Both orbital and copy Gram eigenproblems are computed in FP64.
        u=cpu(self.physical_u(self.x))[self.tie]
        w=cpu(self.split(self.x)[1])
        k=(u@u.transpose(0,2,1))**2
        gr=w.transpose(0,2,1)@k@w
        def eig(a):
            val,v=np.linalg.eigh(a)
            floor=1.e-6*np.maximum(1.e-12,val[:,[-1]])
            return np.maximum(val,floor),v
        l,kl=eig(k)
        h,gr=eig(gr)
        self.kron_kl.copy_(gpu(kl))
        self.kron_gr.copy_(gpu(gr))
        # Tikhonov damping stabilizes almost-null copy directions when
        # the smooth tax has substantial curvature at a small weight.
        lift=0.003 if self.accepted<500 else 0.001
        self.kron_gain.copy_(gpu(1./(l[:,:,None]*h[:,None,:]+lift)))
        self.diag.copy_(self.free/(2*t.maximum(d,1.e-8*d.max().clamp(min=1e-12))))

    def pre(self,z):
        a,b=self.split(z)
        l,h=self.kron_kl,self.kron_gr
        return self.join(a*self.diag,l@((l.mT@b@h)*self.kron_gain)@h.mT)

    def lbfgs(self):
        # Compact two-loop recursion with normalized columns (s_i'y_i=1).
        # ri is the inverse of the upper triangular part of S'Y.
        a=self.ri@(self.hist_s@self.grad.float()).double()
        q=self.grad-(a.float()@self.hist_y).double()
        v=self.pre(q)*self.scale
        b=self.ri.T@(a-(self.hist_y@v.float()).double())
        step=v+(b.float()@self.hist_s).double()
        u,w=self.split(step)
        if self.mode:
            u=u*self.free
        else:
            base,_=self.split(self.x)
            u=u-base*(base*u).sum(1,keepdim=True)
        step=self.join(u,w)
        return step,step@self.grad

    def update(self,g_new):
        s=self.trial-self.x
        y=g_new-self.grad
        sy=s@y
        norm=sy.clamp(min=1.e-35).rsqrt()
        ss,yy=(s*norm).float(),(y*norm).float()
        scale=(sy/(y@self.pre(y)).clamp(min=1.e-35)).clamp(1.e-6,10.)
        r=self.ri[1:,1:].clone()
        col=-r@(self.hist_s[1:]@yy).double()
        self.ri[:-1,:-1].copy_(r)
        self.ri[:-1,-1].copy_(col)
        self.ri[-1,-1].fill_(1.)
        self.hist_s[:-1].copy_(self.hist_s[1:].clone())
        self.hist_y[:-1].copy_(self.hist_y[1:].clone())
        self.hist_s[-1].copy_(ss)
        self.hist_y[-1].copy_(yy)
        self.scale.copy_(scale)
        return sy

    def reset(self):
        self.memory=0
        self.ri.zero_()
        self.hist_s.zero_()
        self.hist_y.zero_()
        self.scale.fill_(1.)

    def propose(self):
        a,b=self.split(self.x-self.alpha*self.direction)
        if not self.mode:
            a=a/t.linalg.vector_norm(a,dim=1,keepdim=True)
        self.trial.copy_(self.join(a,b))

    def monitor(self,tag,info):
        u=cpu(self.physical_u(self.x))
        w=cpu(self.split(self.x)[1])
        y=tensor(u,w,self.tie)
        o,self.dual=self.raw.offsets(y,w,self.dual,steps=110)
        bound,_=core_bound(w)
        aug,slope=core_bound(w,o)
        actual=.5*np.sum(abs(w).sum(1)**2-w.sum(1)**2)
        s,h=summary(self.raw,y,w,o)
        pos=2*np.maximum(np.linalg.eigvalsh(h),0).sum()
        lower=math.sqrt(AIM*(-self.raw.g0+bound))
        lower_fixed=math.sqrt(AIM*(-self.raw.g0+aug+pos))
        # Local linearization of a squared excess hinge. Limit the witness
        # lifetime to 50 accepted steps. Keep the actual copy tax independent.
        excess=max(0.,aug+pos-3.15)
        self.hinge.zero_()
        self.offset.zero_()
        if excess>0. and not self.mode:
            gw=cpu(self.split(self.grad)[1])
            strength=min(excess*1.e-7,.05*np.linalg.norm(gw)/max(np.linalg.norm(slope),1.e-30))
            self.hinge.copy_(gpu(slope*strength))
            self.offset.fill_(-float(np.sum(w*slope)*strength))
        self.log("monitor",phase=tag,step=self.accepted,evals=self.calls,anchors=self.anchors,
                 e_raw_mHa=1000*np.linalg.norm(y.T@y-self.raw.M),e_fit_mHa=info[1],joint=info[0],
                 flat=info[3],smooth_tax=info[4],copy_tax=actual,B_core=aug,B_W=bound,
                 lower_any_offset=lower,lower_fixed_offset=lower_fixed,anchor_drift_mHa=self.drift,
                 dual_estimate=s,backtracks=self.backtracks)
        self.next_dual=self.accepted+500
        return excess>0. and not self.mode

    def solve(self,a,w,steps,tag,locked=None,gamma=GAMMA,beta=BETA,check=False):
        self.setmode(locked is not None)
        self.gamma.fill_(0. if self.mode else gamma)
        self.beta.fill_(beta)
        self.hinge.zero_()
        self.offset.zero_()
        self.free.fill_(True) if locked is None else self.free.copy_(gpu(~locked,t.bool))
        self.x.copy_(self.join(gpu(a),gpu(w)))
        self.reset()
        self.anchor()
        self.trial.copy_(self.x)
        info,g,d=self.eval()
        self.grad.copy_(g)
        self.refresh_metric(d)
        if check:
            self.gradient_check(info,tag)
        it=0
        hinge_end=-1
        while it<steps:
            if self.accepted>=self.next_dual or it==hinge_end:
                if it==hinge_end:
                    self.hinge.zero_()
                    self.offset.zero_()
                    hinge_end=-1
                elif self.monitor(tag,info):
                    hinge_end=it+50
                else:
                    continue
                self.reset()
                self.trial.copy_(self.x)
                info,g,d=self.eval()
                self.grad.copy_(g)
            step,desc=self.graph("lbfgs",self.lbfgs)
            slope=float(desc)
            if not np.isfinite(slope) or slope<=1.e-25:
                if self.memory:
                    self.reset()
                    continue
                break
            self.direction.copy_(step)
            alpha=1.
            success=False
            for back in range(18):
                self.alpha.fill_(alpha)
                self.graph("trial",self.propose)
                got,gg,dd=self.eval()
                # FP64 Armijo comparison and reduction on the anchored
                # residual. Ambiguous comparisons receive a full FP64 replay.
                rhs=info[0]-1.e-4*alpha*slope
                good=np.isfinite(got[0]) and got[0]<=rhs
                if np.isfinite(got[0]) and abs(got[0]-rhs)<max(2.e-14,2.e-9*(got[1]*.001)**2):
                    good=self.full(self.trial)[0] <= self.full(self.x)[0]-1.e-4*alpha*slope
                if good:
                    success=True
                    break
                alpha*=.5
                self.backtracks+=1
            if not success:
                if self.memory:
                    self.reset()
                    continue
                break
            sy=float(self.update(gg))
            if not sy>1.e-24:
                self.reset()
            else:
                self.memory=min(15,self.memory+1)
            self.x.copy_(self.trial)
            self.grad.copy_(gg)
            self.accepted+=1
            self.age+=1
            it+=1
            info=got
            if self.age>=50 or got[2]>self.limit:
                precise=self.anchor()
                drift=abs(precise-info[1])
                self.drift=max(self.drift,drift)
                info,g,dd=self.eval()
                self.grad.copy_(g)
                if drift>.001:
                    self.reset()
            if it%50==0:
                self.refresh_metric(dd)
        self.hinge.zero_()
        self.offset.zero_()
        return (*self.state(),it)

    def gradient_check(self,info,tag):
        rng=np.random.default_rng(312)
        a,w=self.state()
        da=unit(rng.normal(size=a.shape))
        if self.mode:
            da*=cpu(self.free)
        else:
            da-=a*(a*da).sum(1,keepdims=True)
        dw=rng.normal(size=w.shape)*.1
        vec=self.join(gpu(da),gpu(dw))
        vec/=vec.norm()
        analytic=float(self.grad@vec)
        self.direction.copy_(-vec)
        vals=[]
        for h in (1.e-5,-1.e-5):
            self.alpha.fill_(h)
            self.propose()
            vals.append(self.full(self.trial)[0])
        numeric=(vals[0]-vals[1])/2.e-5
        rel=abs(numeric-analytic)/max(1.e-10,abs(numeric))
        ref_f,ref_e=self.full(self.x)
        self.log("gradient_check",phase=tag,analytic=analytic,numeric=numeric,relative=rel,
                 anchor_e_mHa=info[1],direct_e_mHa=ref_e,merit_diff=ref_f-info[0])
        if rel>.005 or abs(info[1]-ref_e)>.001:
            raise RuntimeError("full directional derivative check failed")
        self.trial.copy_(self.x)


