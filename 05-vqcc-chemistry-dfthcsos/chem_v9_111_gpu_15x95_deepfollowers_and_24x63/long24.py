# SPDX-License-Identifier: Apache-2.0
"""Signed continuous fit with periodic covariance sweeps and global LM corrections.
The loss uses the density witness to linearize the absolute spectrum in Lambda.
Direct PyTorch launches throughout, no graph capture.
"""
from continuation import *
from topology import load_wave
from native import Native
class Fast:
    def __init__(self,p,u,w,beta,eta,eps):
        self.p=p
        self.r,self.b,self.c=w.shape
        self.beta,self.eta,self.eps=beta,eta,eps
        self.nu=u.size
        self.x=self.join(gpu(u),gpu(w))
        self.hist=History(len(self.x),22)
        self.trace=gpu(np.where(I==J,1.,0.))
        self.native=Native()
        self.it=0
    def split(self,z):
        return z[:self.nu].view(self.r,self.b,N),z[self.nu:].view(self.r,self.b,self.c)
    def join(self,a,b):return t.cat([a.flatten(),b.flatten()])
    def anchor(self):
        p=self.p
        u,w=self.split(self.x)
        self.u0,self.w0=u,w
        v=p.project(u)
        y=w.mT@v
        self.p0,self.y0=v.float(),y.float()
        self.e0=t.addmm(p.target,y.view(-1,D).T,y.view(-1,D),beta=-1.)
        K=(u@u.mT).square()
        G=w.mT@K@w
        z=(w.float()@self.y0).reshape(-1,D)
        a=u.float().reshape(-1,N)
        m=2*(a@a.T)*(z@z.T)
        d=m.diagonal()
        d.add_(.006*d+.0001*d.mean().clamp_min(1e-12))
        self.B=t.linalg.inv_ex(m)[0]
        l,vl=np.linalg.eigh(cpu(K))
        g,vg=np.linalg.eigh(cpu(G))
        self.l,self.g=gpu(vl),gpu(vg)
        self.wdiag=gpu(1/(l.clip(0)[:,:,None]*g.clip(0)[:,None,:]+.00045))
        self.anchor_err=1000*float(t.linalg.norm(self.e0))
    def pre(self,z):
        a,b=self.split(z)
        du=(self.B@a.reshape(-1,N).float()).view_as(a).double()
        dw=self.l@((self.l.mT@b@self.g)*self.wdiag)@self.g.mT
        return self.join(du,dw)
    def fg(self,z):
        u,w=self.split(z)
        p=self.p
        dp=p.k('diff',((u+self.u0)*.5).float(),(u-self.u0).float(),p.ij,t.empty_like(self.p0))
        v=self.p0+dp
        dy=t.baddbmm((w-self.w0).float().mT@v,self.w0.float().mT,dp)
        delta=dy.view(-1,D).T@(self.y0+.5*dy).view(-1,D)
        e=t.empty_like(delta)
        s=(D+31)//32
        blocks=t.empty(s*s,device='cuda',dtype=t.float64)
        self.native('anchor_residual',(s,s),(32,8),self.e0,delta,e,blocks)
        err=blocks.sum()
        y=self.y0+dy
        grad=(y.view(-1,D)@e).view_as(y)
        # Exact smoothed penalty using projected density and trace per ray.
        ud=(u@self.dual*u).sum(-1)
        yd=(w.mT@ud[:,:,None]).squeeze(-1)
        mag=(w.square()+self.eps**2).sqrt()
        l=mag.sum(1)
        mass=w.sum(1)
        b=mass-yd
        bm=(b.square()+self.eps**2).sqrt()
        tax=.5*((l-mass)*(l+mass)).sum()
        lam=(.25*(l+bm).square()+yd*b).sum()
        db=.5*self.eta*(l+bm)*b/bm
        du=self.eta*(mass-2*yd)-db
        gw=(v@grad.mT).double()
        gw+=(self.beta*l+.5*self.eta*(l+bm))[:,None,:]*w/mag+(db-self.beta*mass+self.eta*yd)[:,None,:]+ud[:,:,None]*du[:,None,:]
        gu=p.k('adj',u.float(),(w.float()@grad).contiguous(),p.sym,t.empty_like(u,dtype=t.float32)).double()
        gu+=2*(w@du[:,:,None])*(u@self.dual)
        f=.25*err+self.beta*tax+self.eta*(lam-283.)
        return f,self.join(tangent(u,gu),gw)
    def step(self):
        u,w=self.split(self.x)
        a,b=self.split(self.hist.apply(self.g0,self.pre))
        d=self.join(tangent(u,a),b)
        slope=float(d@self.g0)
        if not math.isfinite(slope) or slope<=0:return False
        for j in range(19):
            v,z=self.split(self.x-(.5**j)*d)
            trial=self.join(unit(v),z)
            f,g=self.fg(trial);val=float(f)
            if val<self.val-.0001*slope*(.5**j):break
        else:return False
        if float(self.hist.insert(trial-self.x,g-self.g0,self.pre))<=0:self.hist.clear()
        self.x,self.g0,self.val=trial,g,val
        self.it+=1
        return True
    def run(self,limit):
        self.dual=gpu(full(self.p.chem.d))
        self.hist.clear()
        nxt=clock()
        bad=0
        while clock()<limit:
            self.anchor()
            f,self.g0=self.fg(self.x);self.val=float(f)
            if clock()>=nxt:
                log('signed',i=self.it,fit=self.anchor_err,beta=self.beta,eta=self.eta,loss=self.val,**stats())
                nxt=clock()+75
            for _ in range(170):
                if not self.step():
                    self.hist.clear();bad+=1;break
                if clock()>=limit:break
            if bad>=7 or Path('halt').exists():break
        return tuple(cpu(x) for x in self.split(self.x))
def warmcheck(p):
    folder=ROOT.parent/'chem_v9_109_sub200m_shape_physics'/'seeds_sub200'
    for k in ('26_63_20','16_95_26'):
        file=folder/(k+'.npz')
        meta=next(r for r in json.loads((folder/'replay.json').read_text()) if Path(r['file']).name==file.name)
        assert meta['sha256']==sha(file)
        with np.load(file) as z:u,w=z['U'],z['W']
        val=p.error(gpu(u),gpu(w))
        assert abs(val-meta['replay']['e_c_mHa'])<1.e-7
        log('warm109',sha=sha(file),name=k,e2=val,lambda_source=meta['replay']['lambda_eff'])
def main(p,seconds):
    warmcheck(p)
    u,w,o=load_wave(24)
    zero=clock()
    log('original',shape=list(w.shape),e2=p.error(gpu(u),gpu(w)))
    first=int(sys.argv[2]) if len(sys.argv)>2 else 0
    if first:
        assert first==4
        backup=ROOT/'runs'/'push24_3.npz'
        assert sha(backup)=='9e26ff0f52b3938d8966941a5c982a5cd08c270e62f6f5f2da73d0f7cd564a4b'
        with np.load(backup) as z:u,w=z['U'],z['W']
        prev=47.006324193601976
        log('resume24',stage=first,file=backup.name,e2=p.error(gpu(u),gpu(w)))
        zero=clock()-.67*seconds
    best=999
    for i,(end,beta,eta,eps,mix) in enumerate([
        (.15,1.e-7,1.e-7,1.3e-4,.24),(.32,0.,1.4e-7,8.e-5,.04),
        (.52,0.,3.4e-7,5.e-5,.13),(.67,0.,5.8e-7,3.e-5,.05),
        (.84,0.,8.5e-7,1.7e-5,.07),(1.,0.,1.3e-6,9.e-6,.025)]):
        if i<first:continue
        if i and prev<46.957:eta*=.75
        stop=zero+seconds*end
        w=(1-mix)*w+mix*covariance(u,w,24,p.target,8)
        lm=LM(p,u,w,mu=6.e-5,beta=beta,cg=150 if i<2 else 215)
        if i>=4:lm.cg=112;lm.mu=.0006
        lm.lam_penalty=eta;lm.eps=eps
        lm.gap_strength=.25
        for k in range(55):
            try:lm.step()
            except RuntimeError as err:
                if str(err)!='invalid PCG step':raise
                log('rejected_pcg',stage=i,k=k,cg=lm.cg,mu=lm.mu)
                break
            if lm.mu>.18:
                log('damping_limit',stage=i,k=k,cg=lm.cg,mu=lm.mu)
                break
            if clock()+12>stop:break
        u,w=lm.state()
        log('lm24',stage=i,**lm.last,**stats())
        del lm
        flush()
        solver=Fast(p,u,w,beta,eta,eps)
        if i==0:
            solver.dual=gpu(full(p.chem.d))
            solver.anchor()
            f,g=solver.fg(solver.x)
            lm=LM(p,u,w,beta=beta)
            lm.gap_strength=0.;lm.eps=eps;lm.lam_penalty=eta
            lm.linearize()
            diff=float((g-lm.grad).norm()/lm.grad.norm())
            err=abs(float(f)+eta*283.-lm.loss)
            log('signed_check',gradient_relative_error=diff,loss_error=err)
            assert diff<1e-3 and err<1e-9
            del lm
        u,w=solver.run(stop)
        log('cont24',stage=i,steps=solver.it,elapsed=clock()-zero)
        del solver
        flush()
        wc,o,m=p.chem.correct(u,w,iterations=950,spin=250)
        ec=p.error(gpu(u),gpu(wc))
        path=ROOT/'runs'/('push24_'+str(i)+'.npz')
        np.savez(path,U=u,W=wc,H2_I=o,H1_I=p.chem.fixed['H1_I'],Hsym_lower=p.chem.fixed['Hsym_lower'])
        prev=m['lambda_eff']
        log('phase24',stage=i,file=path.name,e_c_mHa=ec,**m,sha=sha(path),elapsed=clock()-zero)
        w=wc
        if prev<=46.97 and ec<best:
            best=ec
            target=ROOT/'checkpoints'/'24_63_24.npz'
            target.write_bytes(path.read_bytes())
            save(target.with_suffix('.json'),dict(sha256=sha(target),e_c_mHa=ec,**m))
        assert peak()<850000000
        if best<=12.7 or Path('halt').exists():break
if __name__=='__main__':
    start()
    try:main(Problem(),int(sys.argv[1]))
    finally:finish()
