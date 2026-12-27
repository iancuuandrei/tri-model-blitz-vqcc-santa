# SPDX-License-Identifier: Apache-2.0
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
    def anchor(self,x,frac,order='metric'):
        a,w=self.split(x)
        _,gram,mass,mu=self.stiffness(x)
        v=a/self.step
        delta=(v-v.round()).abs()
        if order=='metric':scale=mass*mu.sqrt()
        elif order=='trace':scale=mass*w.norm(dim=-1,keepdim=True)
        elif order=='local':
            # Downweight the influence of a few large Gram eigenvalues.
            g=t.linalg.eigh(gram)
            coef=(w@g.eigenvectors)**2
            scale=mass*(coef*g.eigenvalues[:,None].clamp(min=1.e-8).sqrt()).sum(-1,True).sqrt()
        else:raise ValueError(order)
        score=scale*(1.0001-2*delta).pow(2.2)
        score=t.where(self.mask==0,1.e8,score)
        ids=t.topk(score.flatten(),round(frac*a.numel()),sorted=False).indices
        self.mask.view(-1)[ids]=0
        a.copy_(t.where(self.mask==0,v.round()*self.step,a))
        self.metric.copy_(2*mu*mass**2)
def fit_grid(U,W,M,D,E,name,mode='primary',order='local',price=5e-6):
    from batch import solver
    D=pack(D);D/=np.linalg.norm(D)
    F=Chart(M+.00187*np.outer(D,D),W.shape,E,price)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    a,w=F.split(x)
    check=(gpu(U)-F.forward_angles(a)[0]).abs().max()
    print('encoding',name,len(F.levels),float(check),flush=True)
    assert float(check)<2.e-6
    if mode=='probe':
        seq=np.r_[.0007,.0018,.0038,.007,.012,.02,.031,.05,.08,.12,.17,.24,.33,.46,.60,.8,1.]
        initial=220;iters=95;final=560
    else:
        seq=np.r_[np.geomspace(.0001,.015,31),np.linspace(.017,.08,22),np.linspace(.085,.20,18),np.linspace(.21,.5,14),np.linspace(.525,1,13)]
        initial=650;iters=200;final=1400
    start=time.monotonic()
    run=solver(F,x,hist=11,eps=.00065)
    x=run(x,initial)
    for k,j in enumerate(seq):
        F.anchor(x,j,order)
        F.ste.fill_(.02 if j<.3 else (.008 if j<.95 else 0.))
        x=run(x,iters if j<1 else final)
        if k%4==0 or k==len(seq)-1:
            val=float(F.value_grad(x)[2].sqrt())
            print('locked',k+1,'/',len(seq),round(j,6),val*1000,'ms/iter',round(1000*(time.monotonic()-start)/(initial+iters*(k+1)),3),flush=True)
    a,w=F.split(x)
    W=cpu(w).astype(float)
    q=np.rint(cpu(a).astype(float)*(64/np.pi)).astype(np.int64)%128
    U=decode_on(q,E)
    e,pen=calc(U,W,M)
    np.savez(name+'.npz',angle_words=q,w=W,bits=7,tree_edges=E,progress=1.)
    print('EXACT GRID',name,e*1000,pen,'GPU reserved',t.cuda.max_memory_reserved(),flush=True)
    return e
if __name__=='__main__':
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    f=np.load('reference.npz')
    M=f['v'];D=np.load('density.npy')
    for job in sys.argv[1:]:
        src,tree,mode,order,name=job.split(':')
        U,W=loadvw(src)
        meta=json.loads(Path(src+'-trees.json').read_text())
        E=np.array(meta['records'][meta['choice'] if tree=='pick' else tree]['edges'])
        fit_grid(U,W,M,D,E,name,mode,order)

