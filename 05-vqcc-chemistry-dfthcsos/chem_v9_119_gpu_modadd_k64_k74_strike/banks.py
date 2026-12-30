# SPDX-License-Identifier: Apache-2.0
"""#119. Shared-angle continuation with an independent offset gauge per donor.
Residual and smoothed norm differential adapted from #111 long24 and v9_lock.
"""
from v9_lock import *
from span import encode_angles,decode_angles,arrange_balanced_donors,relax_psd_span

SHAPES={15:'15_95_29',24:'24_63_24'}
MODES=['perbank','affine','selective40','selective25','msb4','msb3']
def payload(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def seed(r,K,mode,source,distribute=False):
    tag=SHAPES[r]
    warmed=source=='deep'
    if warmed:
        file=next(S116.glob(f'deep_{tag}_K{K}_{mode}_*.npz'))
        z=payload(file)
        pi,ed,w,u=z['pi'],z['edges'],z['W'],z['U']
        # Return weights to the gauge of their low-Lambda source.
        ref0=payload(S106/'exports/15_95_29_margin.npz' if r==15 else SRC/'checkpoints/24_63_24.npz')['W']
        w=align(w,ref0.reshape(-1,w.shape[-1])[z['order']].reshape(w.shape))
    else:
        file=(SRC if r==15 else S111)/'checkpoints'/(tag+'.npz')
        z=payload(file)
        assert sha(file)==json.loads(file.with_suffix('.json').read_text())['sha256']
        w,u=z['W'],z['U']
        ed=payload(S106/('exports/15_95_29_margin.npz' if r==15 else 'checks/b2joint_3.npz'))['tree_edges']
    b,c=w.shape[1:]
    ad=np.arange(N,N+r*b)
    h,l=ad//16,ad%16
    H=int(h.max())+1
    bits=((np.arange(H)[:,None]>>np.arange(7))&1).astype(float)
    if not warmed:
        # Bank 4 holds four free two-body rows; avoid wasting any of the K full banks.
        pi=(np.arange(H)-5)%K
        if mode=='affine':
            rng=np.random.default_rng(4119+K+r)
            pi[5+K:]=np.resize(rng.permutation(K),H-5-K)
        if distribute:
            # Place one or two weak rows per low slot, distribute collisions
            # over sectors before the within-sector importance permutation.
            ids=np.arange(5,H)
            groups=np.stack([np.bincount((ad[h==j]-N)//b,minlength=r) for j in ids])
            recv=np.zeros(r,int)
            weak=[]
            for _ in range(H-5-K):
                score=((recv+groups)**3).sum(1)
                score[weak]=10**12
                j=int(score.argmin());weak.append(j)
                recv+=groups[j]
            free=np.delete(ids,weak)
            pi[free]=np.arange(K)
            pi[ids[weak]]=np.random.default_rng(r+119+K).permutation(K)[:len(weak)]
        pi[4]=pi[-1]
    slots=pi[h]*16+l
    slots[:4]=16*K+np.arange(4)
    slot,inv=np.unique(slots,return_inverse=True)
    if warmed:
        rawslots=pi[h]*16+l
        ht=np.unique(rawslots,return_inverse=True)[1]
        P=z['P_mat']
        th=z['tb'][ht]+(bits@P if mode=='affine' else P)[h]
        assert np.max(abs(decode_angles(th,ed)-u.reshape(-1,N)))<2e-12
        G=(u@tr(u))**2
        weight=((w@(tr(w)@G@w))*w).sum(-1).ravel()
        wh=np.bincount(h,weight)
        donor=np.array([max(np.flatnonzero(pi[5:]==d)+5,key=lambda i:wh[i],default=4) for d in range(K)])
    else:
        if distribute:
            import span3
            u,w,order,donor,isdon=span3.arrange_balanced_donors(u,w,K,pi)
        else:
            u,w,order,donor,isdon=arrange_balanced_donors(u,w,K,pi)
        assert not isdon[4]
        th=encode_angles(u.reshape(-1,N),ed)
        rng=np.random.default_rng(119000+100*r+K)
        P=rng.integers(-2,3,(7 if mode=='affine' else H,75))*np.pi/4
        if mode!='affine':P[donor]=0
        if mode.startswith('selective'):
            m=int(mode[9:])
            mass=((w@(tr(w)@(u@tr(u))**2@w))*w).sum(-1)
            amp=decode_angles(th,ed,True)[1]
            score=(mass.ravel()@amp**2)
            keep=np.argsort(-score[:40])[:m]
            P[:,np.setdiff1d(np.arange(75),keep)]=0
        if mode.startswith('msb'):
            grid=np.pi*2/2**int(mode[-1])
            P[:]=rng.integers(0,2**int(mode[-1]),P.shape)*grid
            P[donor]=0
        w.reshape(-1,c)[(h!=4)&(donor[pi[h]]!=h)]=0
    basehigh=donor[pi[h]]
    basehigh[:4]=4
    # Gauge the reference shift to zero. Affine differences are H(h)-H(donor).
    design=bits if mode=='affine' else np.eye(H)
    mat=design[h]-design[basehigh]
    if mode!='affine':
        P=P-P[donor[pi]]
        P[:5]=0
        mat=design[h]*(h!=basehigh)[:,None]
    active=np.ones(75)
    if mode.startswith('selective'):
        active[:]=0;active[keep]=1
    if mode.startswith('msb'):active[:]=0
    reps=np.empty(len(slot),int)
    reps[inv]=np.arange(len(inv))
    own=np.flatnonzero(basehigh==h)
    reps[inv[own]]=own
    tb=(th-mat@P)[reps] if warmed else th[reps]
    return dict(tb=tb,P=P,w=w,ed=ed,slot=slot,inv=inv,mat=mat,active=active,donor=donor,pi=pi,
             source=str(file),source_sha256=sha(file),K=K,mode=mode)

class Bank:
    def __init__(self,p,s):
        self.p=p
        self.s=s
        self.chart=Chart(np.ascontiguousarray(s['ed']))
        self.r,self.b,self.c=s['w'].shape
        self.nb,self.na=s['tb'].size,s['P'].size
        self.x=self.join(gpu(s['tb']),gpu(s['P']),gpu(s['w']))
        self.inv=gpu(s['inv'],t.long)
        self.mat=gpu(s['mat'])
        self.active=gpu(s['active'])
        self.hist=History(len(self.x),18)
        self.dual=gpu(full(p.chem.d))
        self.it=0
        self.eta=3e-6
        self.eps=6e-5
        self.beta=0.
    def join(self,*a):return t.cat([z.flatten() for z in a])
    def split(self,z):
        n=self.nb+self.na
        return z[:self.nb].view(-1,75),z[self.nb:n].view(-1,75),z[n:].view(self.r,self.b,self.c)
    def forward(self,z):
        b,a,w=self.split(z)
        th=b.index_select(0,self.inv)+self.mat@a
        u,aux=self.chart.forward(th)
        return u.view(self.r,self.b,N),w,aux
    def reduce(self,z):
        a=z.new_zeros((self.nb//75,75))
        return a.index_add_(0,self.inv,z)
    def anchor(self):
        u,w,aux=self.forward(self.x)
        self.u0,self.w0=u,w
        v=self.p.project(u)
        y=w.mT@v
        self.p0,self.y0=v.float(),y.float()
        self.e0=t.addmm(self.p.target,y.view(-1,D).T,y.view(-1,D),beta=-1.)
        K=(u@u.mT).square()
        G=w.mT@K@w
        mass=2*((w@G)*w).sum(-1).reshape(-1,1)
        h=mass*aux[0].square()
        self.diag=1/self.reduce(h).clamp_min(3e-10)
        self.diaga=self.active/(self.mat.square().T@h).clamp_min(3e-9)
        l,vl=np.linalg.eigh(cpu(K))
        g,vg=np.linalg.eigh(cpu(G))
        self.l,self.g=gpu(vl),gpu(vg)
        self.wdiag=gpu(1/(l.clip(0)[:,:,None]*g.clip(0)[:,None,:]+.00035))
    def pre(self,z):
        b,a,d=self.split(z)
        dw=self.l@((self.l.mT@d@self.g)*self.wdiag)@self.g.mT
        return self.join(b*self.diag,a*self.diaga,dw)
    def fg(self,z):
        u,w,aux=self.forward(z)
        p=self.p
        dp=p.k('diff',((u+self.u0)*.5).float(),(u-self.u0).float(),p.ij,t.empty_like(self.p0))
        v=self.p0+dp
        dy=t.baddbmm((w-self.w0).float().mT@v,self.w0.float().mT,dp)
        delta=dy.view(-1,D).T@(self.y0+.5*dy).view(-1,D)
        e=t.empty_like(delta)
        s=(D+31)//32
        blocks=t.empty(s*s,device='cuda',dtype=t.float64)
        self.chart.native('anchor_residual',(s,s),(32,8),self.e0,delta,e,blocks)
        err=blocks.sum()
        y=self.y0+dy
        grad=(y.view(-1,D)@e).view_as(y)
        ud=(u@self.dual*u).sum(-1)
        yd=(w.mT@ud[:,:,None]).squeeze(-1)
        mag=(w.square()+self.eps**2).sqrt()
        l=mag.sum(1)
        mass=w.sum(1)
        b=mass-yd
        bm=(b.square()+self.eps**2).sqrt()
        tax=.5*((l-mass)*(l+mass)).sum()
        lam=(.25*(l+bm).square()+.20*mass*yd-.40*yd.square()).sum()
        db=.5*self.eta*(l+bm)*b/bm
        du=self.eta*(.20*mass-.80*yd)-db
        gw=(v@grad.mT).double()
        gw+=(self.beta*l+.5*self.eta*(l+bm))[:,None,:]*w/mag+(db-self.beta*mass+.20*self.eta*yd)[:,None,:]+ud[:,:,None]*du[:,None,:]
        gu=p.k('adj',u.float(),(w.float()@grad).contiguous(),p.sym,t.empty_like(u,dtype=t.float32)).double()
        gu+=2*(w@du[:,:,None])*(u@self.dual)
        gt=self.chart.backward(gu.reshape(-1,N),aux)
        f=.25*err+self.beta*tax+self.eta*(lam-283.)
        return f,self.join(self.reduce(gt),self.active*(self.mat.T@gt),gw)
    def solve(self,count):
        self.hist.clear()
        self.anchor()
        f,g=self.fg(self.x);f=float(f)
        for k in range(count):
            if k and k%120==0:
                self.anchor()
                f,g=self.fg(self.x);f=float(f)
            d=self.hist.apply(g,self.pre)
            slope=float(d@g)
            if not math.isfinite(slope) or slope<=0:
                self.hist.clear()
                d=self.pre(g);slope=float(d@g)
            for j in range(19):
                a=.5**j
                z=self.x-a*d
                value,ng=self.fg(z)
                new=float(value)
                if new<f-.0001*a*slope:break
            else:break
            if float(self.hist.insert(z-self.x,ng-g,self.pre))<=0:self.hist.clear()
            self.x,f,g=z,new,ng
            self.it+=1
    def state(self):
        u,w,_=self.forward(self.x)
        return cpu(u),cpu(w)
    def replace(self,w):
        self.split(self.x)[-1].copy_(gpu(w))
    def correct(self,spin=140,n=480):
        u,w=self.state()
        self.p.chem.prev=None
        wc,o,m=self.p.chem.correct(u,w,iterations=n,spin=spin)
        ec=self.p.error(gpu(u),gpu(wc))
        self.replace(wc)
        return u,wc,o,dict(**m,e2_mHa=ec,it=self.it,eta=self.eta)
    def export(self,name,u,w,o):
        s=self.s
        b,a,_=map(cpu,self.split(self.x))
        pi=s['pi']
        alpha=(((np.arange(len(pi))[:,None]>>np.arange(7))&1)@a if s['mode']=='affine' else a).copy()
        alpha[:5]=0
        base=np.zeros((s['K']*16+4,75))
        base[s['slot']]=b
        B=base[:-4].reshape(-1,16,75)-alpha[s['donor'],None,:]
        ad=np.arange(80,N+self.r*self.b)
        th=np.vstack((base[-4:],B[pi[ad//16],ad%16]+alpha[ad//16]))
        assert np.max(abs(u.reshape(-1,N)-decode_angles(th,s['ed'])))<3e-12
        h=self.p.chem.base-full(o.ravel()@tensor(u,w))
        one=np.linalg.eigh(h)[1].T
        fixed=self.p.chem.fixed
        np.savez(name,U=u,W=w,H2_I=o+w.sum(1),offset=o,U1=one,H1_I=fixed['H1_I'],Hsym_lower=fixed['Hsym_lower'],
            tree_edges=s['ed'],B=B,alpha=alpha,P=a,pi_map=pi,free4=base[-4:],active=s['active'],donor=s['donor'],mode=s['mode'])

def attempt(p,r,K,mode,source,cycles=5,steps=100):
    tag=f'{r}_K{K}_{mode}_{source}_v2'
    zero=clock()
    s=seed(r,K,mode,source)
    job=Bank(p,s)
    u,w=job.state()
    before=p.error(gpu(u),gpu(w))
    if source!='deep':
        w=covariance(u,w,job.c,p.target,6)
        job.replace(w)
    log('initial',tag=tag,e2=before,infile=s['source'],digest=s['source_sha256'])
    trace=[]
    best=(True,float('inf'))
    job.eta=(1.25e-5 if source=='deep' else 2.1e-5)*(1+(74-K)*.062)
    for i in range(cycles+6):
        if i:job.solve(steps)
        u,w,o,m=job.correct(spin=105 if i==0 else 65,n=250)
        trace.append(m)
        log('cycle',tag=tag,i=i,elapsed=clock()-zero,**m,**stats())
        key=m['lambda_eff']>=47.,m['e2_mHa']+max(0,m['lambda_eff']-47)*4
        if i>=cycles and key<best:
            best=key
            job.export('checkpoints/'+tag+'.npz',u,w,o)
            marked=i
        if i>=cycles and m['lambda_eff']<47.:break
        gain=np.clip(1+(m['lambda_eff']-46.91)*2,.36,2.1)
        if i==0 and source!='deep':gain=.65
        if i>=cycles:gain=max(1.6,gain)
        job.eta=float(np.clip(job.eta*gain,1e-7,8.e-4))
        job.eps=max(1e-5,job.eps*.70)
        assert peak()<850000000
    file=ROOT/'checkpoints'/(tag+'.npz')
    z=payload(file)
    ra,rc,rk=relax_psd_span(z['U'],job.r*job.c)
    rec=dict(tag=tag,source=s['source'],source_sha256=s['source_sha256'],sha256=sha(file),trace=trace,selected=marked,
             **trace[marked],relax_all_psd_mHa=ra,relax_rc_psd_mHa=rc,rank=rk,elapsed=clock()-zero)
    save(file.with_suffix('.json'),rec)
    log('endpoint',**{k:v for k,v in rec.items() if k!='trace'})
    return rec
if __name__=='__main__':
    start()
    try:
        p=Problem()
        attempt(p,int(sys.argv[1]),int(sys.argv[2]),*sys.argv[3:5],int(sys.argv[5]),int(sys.argv[6]))
        del p
    finally:finish()




