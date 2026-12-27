# SPDX-License-Identifier: Apache-2.0
"""A non-greedy chart fit. Alternates a continuous fit and a bounded dual update."""
from progressive import *
class Consensus(Scheduled):
    def value_grad(self,x):
        a,w=self.split(x)
        val,g,e=super().value_grad(x)
        da,dw=self.split(g)
        diff=(a-self.target)
        force=self.rho*self.metric*diff
        return val+.5*(diff*force).sum(),asvec(da+force*self.mask,dw),e
    def pre(self,x,eps):
        u,p,q=super().pre(x,eps)
        return u/(1.+u*self.metric*self.rho),p,q
def fit(src,tree,name,adjust=.14,boost=.30,price=6.6e-6,stages=60,iterations=114):
    U,W=loadvw(src)
    M=np.load('reference.npz')['v']
    D=pack(np.load('density.npy'));D/=np.linalg.norm(D)
    meta=json.loads(Path('long45-trees.json').read_text())
    E=np.array(meta['records'][tree]['edges'])
    F=Consensus(M+.0019*np.outer(D,D),W.shape,E,price)
    x=asvec(gpu(encode_on(U,E)),gpu(W))
    a,w=F.split(x)
    F.target=a.clone()
    F.rho=gpu(0.)
    offset=t.zeros_like(a)
    run=solver(F,x,hist=11,eps=.00065)
    x=run(x,520)
    t0=time.monotonic()
    for k,rho in enumerate(np.geomspace(.00007,.9,stages)):
        a,w=F.split(x)
        _,g,mass,mu=F.stiffness(x)
        risk=2*mu*(mass**2)
        # Temper the curvature so that small nonlocal tails can match the grid.
        F.metric.copy_(risk.clamp(min=1e-14)**(1.-boost)*risk.mean()**boost)
        v=a/F.step
        z=(v+offset).round()
        F.target.copy_((z-offset)*F.step)
        F.rho.fill_(rho)
        x=run(x,iterations)
        new=F.split(x)[0]/F.step
        offset=((.81*offset+adjust*(new-z))*(.2 if rho>.05 else 1.)).clamp(min=-.38,max=.38)
        if k%6==0 or k+1==stages:
            e=float(F.value_grad(x)[2].sqrt())*1e3
            qerr=float(F.value_grad(asvec(new.round()*F.step,F.split(x)[1]))[2].sqrt())*1e3
            print(name,k,round(rho,6),e,qerr,round(time.monotonic()-t0,1),flush=True)
    F.rho.zero_()
    F.mask.zero_()
    a,w=F.split(x);a.copy_(t.round(a/F.step)*F.step)
    x=run(x,1200)
    a,w=F.split(x)
    w=cpu(w).astype(float)
    q=np.rint(cpu(a).astype(float)*(64/np.pi)).astype(np.int64)%128
    U=decode_on(q,E)
    y=makeY_gpu(U,w)
    e=float((y.T@y-gpu(M,t.float64)).norm())
    s=np.abs(w.sum(1));pen=.25*np.sum((np.abs(w).sum(1)+.465*s)**2-(1.465*s)**2)
    np.savez(name+'.npz',angle_words=q,w=w,bits=7,tree_edges=E,progress=1.)
    print('EXACT GRID',name,e*1000,pen,'GPU reserved',t.cuda.max_memory_reserved(),flush=True)
    return e
if __name__=='__main__':
    t.manual_seed(6841);t.use_deterministic_algorithms(True)
    fit('long45','relative','ad45')
    fit('long48','two_only','ad48',adjust=.05,boost=.12)
