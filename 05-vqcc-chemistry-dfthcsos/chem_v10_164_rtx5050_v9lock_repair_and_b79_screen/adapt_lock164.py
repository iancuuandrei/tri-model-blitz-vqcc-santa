# SPDX-License-Identifier: Apache-2.0
"""Generate the repaired implementation from the read-only #146 source."""
from pathlib import Path
src=Path('../chem_v10_146_rtx5050_r9_r8_lowA_sub243m')
code=(src/'v9_lock.py').read_text(encoding="utf-8-sig").split('\ndef run(p,r,tag')[0]
code='# Modified #164: masked guide curvature, Schur rounding and exact BCD relocks.\n'+code
code=code.replace('beta=1.5e-6','beta=2.e-7')
code=code.replace('self.active=job.active','self.active=job.active\n        self.guide=job.guide.clone()')
code=code.replace('    def linearize(self):','''    def penalty(self,x):
        return (self.guide*(64*x).sin().square()).sum()/4096
    def linearize(self):''')
code=code.replace('        g.copy_(self.project(g.float()).double())','''        # dtheta = diag(1/amp) T du. Curvature of sin^2(64 th)/4096 is
        # 2 cos(128 th). Shift only the negative eigenvalues for PSD PCG.
        self.loss+=float(self.penalty(self.th))
        gg=self.inv*self.guide*(128*self.th).sin()/64
        g.copy_(self.project(g.float()).double()+(self.T.mT@gg[...,None]).view_as(g))
        exact=2*self.inv.square()*self.guide*(128*self.th).cos()
        self.guide_H=(self.T.mT@(exact.clamp_min(0)[...,None]*self.T)).float()''')
code=code.replace('return self.join(self.project(du),dw)','''z,_=self.split(v)
        curvature=(self.guide_H@z.view(-1,N,1)).view_as(du)
        return self.join(self.project(du)+curvature,dw)''',1)
code=code.replace('loss=float(self.point(un,wn)[0])','loss=float(self.point(un,wn)[0]+self.penalty(th))')
code=code.replace('        self.h=None','''        self.h=None
        self.residual=t.zeros_like(self.guide)
        self.flips=self.refresh_count=0''')
i=code.index('    def lock(self,target,j):')
k=code.index('    def polish(self,count,cg):')
code=code[:i]+'''    def prices(self):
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
        v=th/STEP
        lo=v.floor()
        hi=v.ceil()
        def cost(q):
            d=q*STEP-th
            return grad*d+.5*h*d.square()
        cl,ch=cost(lo),cost(hi)
        q=t.where(cl<=ch,lo,hi)
        # Exact integers have coincident floor/ceil and highest confidence.
        conf=t.where(hi==lo,1.,(ch-cl).abs()/(.5*STEP**2*h+1e-30))
        priority=(h*(.025+conf.clamp_max(1)).pow(.67)).masked_fill(~self.active,-1)
        more=target-(self.nu-int(self.active.sum()))
        vals,ix=t.topk(priority.flatten(),more,sorted=False)
        assert more>0 and float(vals.min())>=0.
        delta=q*STEP-th
        self.residual.view(-1)[ix]=((grad*delta).abs()+.5*h*delta.square()).view(-1)[ix]
        self.flips+=int((q!=v.round()).view(-1)[ix].sum())
        self.active.view(-1)[ix]=False
        th.view(-1)[ix]=q.view(-1)[ix]*STEP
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
    def cycle(self,tag,cycle,stages,steps):
        zero=clock()
        n=int(self.active.sum())
        assert n>=stages and stages>=4
        # Spend most steps on the first, stiffest directions.
        counts=np.rint(np.geomspace(15 if cycle==1 else 90,n,stages)).astype(int)
        for i in range(1,len(counts)):counts[i]=max(counts[i-1]+1,counts[i])
        assert counts[-1]==n
        self.flips=self.refresh_count=0
        for j,count in enumerate(counts,1):
            target=int(count)+self.nu-n
            self.lock(target,j)
            budget=steps if count<n*.12 else int(.85*steps)
            self.solve(budget if j<stages else 280)
            if j in {1,stages//5,2*stages//5,3*stages//5,4*stages//5,stages-1}:
                self.polish(4 if cycle==1 else 2,76)
            assert int(self.active.sum())==n-count
            if j%20==0 or j in (1,stages):
                self.checkpoint(tag,j)
                log('locking',tag=tag,cycle=cycle,j=j,stages=stages,locked=target,
                    flips=self.flips,schur=self.refresh_count,it=self.it,lm=self.lm,
                    elapsed=clock()-zero,tilted_mHa=self.anchor(),**stats())
        assert self.refresh_count==stages
        self.bcd(10)
        self.checkpoint(tag,stages)
''' +code[k:]
code=code.replace('edges=self.chart.ed,stage=j','edges=self.chart.ed,stage=j,residual=cpu(self.residual),beta=self.beta')
Path('v9_lock_repaired.py').write_text(code,encoding='utf-8')

