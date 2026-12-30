# SPDX-License-Identifier: Apache-2.0
"""Shared-coordinate matrix-free GN/LM trust steps for #119.
Use H=J' H_U J with J from the amplitude-weighted Givens tangents and the
bank map. W-block metric comes from the same coupled normal equations."""
from depth119 import *
class Reduced:
    def __init__(self,j,mu=0.00015,cg=84):
        self.j=j
        u,w=j.state()
        self.lm=LM(j.p,u,w,mu=mu,beta=0.,cg=cg)
        self.lm.gap_strength=.18
        self.lm.eps=9e-6
        self.lm.lam_penalty=2.2e-6
        self.mat=j.mat.float()
        self.ok=0
    def push(self,x):
        j=self.j
        b,a,w=j.split(x)
        th=b.index_select(0,j.inv)+self.mat@a
        return self.lm.join((self.J.mT@th[:,:,None]).reshape(-1),w)
    def pull(self,v):
        j=self.j
        u,w=self.lm.split(v)
        th=(self.J@u.reshape(-1,N,1)).squeeze(-1)
        return j.join(j.reduce(th),self.mat.T@th,w)
    def normal(self,v):
        return self.pull(self.lm.normal(self.push(v)))+self.reg*v
    def pre(self,v):
        j=self.j
        b,a,w=j.split(v)
        return j.join(b*self.invB,a*self.invA,(self.lm.L@w.reshape(-1,j.c,1)).view_as(w))
    def form(self):
        j,l=self.j,self.lm
        l.u,l.w,aux=j.forward(j.x)
        l.linearize()
        l.setup()
        b,a,w=j.split(j.x)
        theta=b[j.inv]+j.mat@a
        self.J=(basis(theta,j.s['ed'])*aux[0][:,:,None]).float()
        mass=(l.Hu.view(-1,1)/l.mu).clamp_min(1.e-10)
        D0=aux[0].float().square()*mass
        hB,hA=j.reduce(D0),self.mat.square().T@D0
        self.reg=j.join(l.mu*(hB*.04+1.e-7),l.mu*(hA*.04+1e-6),t.zeros_like(l.W))
        self.invB=(hB+1.e-9).reciprocal()
        self.invA=(hA+1.e-8).reciprocal()
        self.g=self.pull(l.grad.float())
    def solve(self):
        r=-self.g
        x=t.zeros_like(r)
        s=self.pre(r)
        rz=r@s
        for i in range(self.lm.cg):
            h=self.normal(s)
            alpha=rz/(s@h).clamp_min(1.e-35)
            x+=alpha*s;r-=alpha*h
            z=self.pre(r)
            new=r@z
            s.mul_(new/rz.clamp_min(1.e-35)).add_(z)
            rz=new
        return x
    def step(self):
        self.form()
        j,l=self.j,self.lm
        d=self.solve()
        if not bool(t.isfinite(d).all()):
            l.mu*=8;return False
        for v in j.split(d)[:2]:v.clamp_(-.23,.23)
        h=self.normal(d)
        lin=-float(self.g@d)
        quad=float(d@h)
        for k in range(7):
            a=.5**k
            z=j.x+a*d.double()
            u,w,_=j.forward(z)
            new=float(l.point(u,w)[0])
            gain=(l.loss-new)/max(1e-20,a*lin-.5*a*a*quad)
            if new<l.loss and gain>.01:
                j.x=z
                self.ok+=1
                j.it+=1
                l.mu=max(1e-7,l.mu*(.65 if gain>.75 and k==0 else 1.65 if k or gain<.25 else 1.))
                return True
        l.mu*=4.
        return False

def run(p,rec):
    tag=rec['tag']+'_lm'
    if Path('checkpoints/'+tag+'.json').exists():return
    j=restore(p,rec);solver=Reduced(j)
    t0=clock()
    trace=[];best=(True,float('inf'))
    for i in range(8):
        if i%2==0:
            solver.lm.mu=.00012
            for k in range(11):
                solver.step()
                if solver.lm.mu>.04:break
        else:
            j.eps=6e-6;j.eta=2.15e-6
            j.solve(370)
        u,w,o,m=j.correct(spin=145,n=480)
        m.update(lm=solver.ok,prior_steps=rec['it']+rec['prior_steps'])
        log('cycle',tag=tag,i=i,elapsed=clock()-t0,**m,**stats())
        trace.append(m)
        key=m['lambda_eff']>=47.,m['e2_mHa']
        if key<best:
            best=key;marked=i
            j.export('checkpoints/'+tag+'.npz',u,w,o)
        if key[0]==False and key[1]<=16.48:break
        assert peak()<850000000
    publish(j,tag,trace,marked,t0)
if __name__=='__main__':
    start()
    try:run(Problem(),json.loads(next(Path('checkpoints').glob('*_long.json')).read_text()))
    finally:finish()

