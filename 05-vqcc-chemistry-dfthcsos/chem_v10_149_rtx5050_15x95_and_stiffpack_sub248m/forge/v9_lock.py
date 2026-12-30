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
        self.eps=job.eps
        self.gap_strength=0.
        self.lam_penalty=0.
    def project(self,h):
        return (self.Proj@h.view(-1,N,1)).view_as(h)
    def linearize(self):
        super().linearize()
        amp=self.chart.forward(self.th)[1][0]
        self.inv=t.where(self.active & (amp.abs()>1.e-7),amp.reciprocal(),0.)
        self.T=basis(self.th,self.chart.ed)*self.inv.ne(0)[:,:,None]
        self.Proj=(self.T.mT@self.T).float()
        g,_=self.split(self.grad)
        g.copy_(self.project(g.float()).double())
    def normal(self,v):
        h=super().normal(v)
        du,dw=self.split(h)
        return self.join(self.project(du),dw)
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
            loss=float(self.point(un,wn)[0])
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
    def __init__(self,p,ed,u,w,beta=1.5e-6):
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
        f=.25*err+self.beta*tax+(self.guide*(64*th).sin().square()).sum()/4096
        gt=(gt+self.guide*(128*th).sin()/64)*self.active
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
    def lock(self,target,j):
        th,w=self.split(self.x)
        if self.h is None or j%5==1:
            u,aux=self.chart.forward(th)
            self.h=stiffness(th,w,self.chart.ed,u,aux[0])*.25
            self.prevamp=aux[0].square()
        amp=self.chart.forward(th)[1][0].square()
        h=self.h*((amp+1.e-15)/(self.prevamp+1.e-15)).clamp(.05,20)
        v=th/STEP
        q=v.round()
        priority=(h*(1.025-2*(v-q).abs()).clamp_min(.005)**.67).masked_fill(~self.active,-1)
        more=target-(self.nu-int(self.active.sum()))
        vals,ix=t.topk(priority.flatten(),more,sorted=False)
        self.active.view(-1)[ix]=False
        th.view(-1)[ix]=q.view(-1)[ix]*STEP
        rate=min(.078,max(.00045,.004*(target/self.nu/.02)**.74))
        self.guide=rate*h*(h/(h+vals.min().clamp_min(1.e-20)))**3*self.active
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
        np.savez(tmp,theta=th,w=w,active=active,edges=self.chart.ed,stage=j)
        tmp.replace(path.with_suffix('.npz'))
def run(p,r,tag,stages=230,steps=124,beta=1.5e-6,source=None):
    (ROOT/'runs').mkdir(exist_ok=True)
    zero=clock()
    u,w,o=load_wave(r)
    file=ROOT/'runs'/f'{tag}.tree.json'
    ed=np.array(json.loads(file.read_text())['edges']) if file.exists() else select(u,w,o,p,tag)
    flush()
    job=Lock(p,ed,u,w,beta)
    first=1
    if source:
        with np.load(ROOT/'runs'/f'{source}.npz') as z:
            assert np.array_equal(ed,z['edges'])
            job.x=job.join(gpu(z['theta']),gpu(z['w']))
            job.active=gpu(z['active'],t.bool)
            first=int(z['stage'])+1
    else:
        log('input',tag=tag,**job.measure(),**stats())
    counts=np.rint(np.geomspace(15,job.nu,stages)).astype(int)
    for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
    assert counts[-1]==job.nu
    for j in range(first,stages+1):
        target=int(counts[j-1])
        job.lock(target,j)
        budget=steps if target<job.nu*.12 else int(.84*steps)
        job.solve(budget if j<stages else 480)
        if j in [1,stages//6,stages//3,stages//2,2*stages//3,4*stages//5,9*stages//10,stages-1]:
            job.polish(4,72)
        if j%10==0 or j in (1,stages):
            job.checkpoint(tag,j)
            rec=job.measure()
            log('lock',tag=tag,j=j,locked=target,elapsed=clock()-zero,it=job.it,lm=job.lm,evals=job.evals,**rec,**stats())
            # Colab has its own host memory budget.
            if j%50==0:job.checkpoint(tag+str(j),j)
            if (ROOT/'halt').exists():return
if __name__=='__main__':
    start()
    try:
        run(Problem(),int(sys.argv[1]),sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),float(sys.argv[5]),*sys.argv[6:])
    finally:finish()
