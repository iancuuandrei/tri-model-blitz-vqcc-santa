# SPDX-License-Identifier: Apache-2.0
"""Periodic grid penalty and local copy-space metric in a positive chart."""
from angular import *
from batch import solver
class Positive(Chart):
    def value_grad(self,x):
        a,q=self.split(x)
        val,g,e=super().value_grad(asvec(a,q*q))
        ga,gw=self.split(g)
        return val,asvec(ga,2*q*gw),e
    def pre(self,x,eps=.003):
        a,q=self.split(x)
        w=q*q
        z,gram,mass,mu=self.stiffness(asvec(a,w))
        hw=4*w*gram.diagonal(dim1=1,dim2=2).unsqueeze(1)
        low=eps*hw.mean().clamp(min=1e-10)
        blocks=4*(q.unsqueeze(3)*q.unsqueeze(2))*gram[:,None]
        blocks.diagonal(dim1=-2,dim2=-1).add_(.045*hw+low)
        inv=t.linalg.cholesky_ex(blocks)
        assert not bool(inv.info.any())
        uz=1./(2*(mu+eps*mu.mean())*(mass**2+.000015))
        return uz,t.cholesky_inverse(inv.L)
    def h0(self,g,pre):
        a,q=self.split(g)
        return asvec(a*pre[0],(pre[1]@q.unsqueeze(-1)).squeeze(-1))
    def seal(self,x,frac,order='local'):
        a,q=self.split(x)
        ax=asvec(a,q*q)
        self.anchor(ax,frac,order)
        a.copy_(self.split(ax)[0])
        self.metric.mul_(self.mask)
def optimize(src,tree,name,mode='quick',order='local'):
    U,W=loadvw(src)
    if tree=='reference':
        from angles import edges
        E=edges
    else:
        trees=json.loads(Path(src+'-trees.json').read_text())
        E=np.array(trees['records'][trees['choice'] if tree=='pick' else tree]['edges'])
    M=np.load('reference.npz')['v']
    D=pack(np.load('density.npy'));D/=np.linalg.norm(D)
    F=Positive(M+.0019*np.outer(D,D),W.shape,E,0.)
    x=asvec(gpu(encode_on(U,E)),gpu(np.sqrt(W)))
    check=np.max(np.abs(cpu(F.forward_angles(F.split(x)[0])[0])-U))
    print('positive',src,tree,name,len(F.levels),check,flush=True)
    assert check<2e-6
    quick=mode=='quick'
    run=solver(F,x,hist=13,eps=.0028)
    x=run(x,280 if quick else 800)
    # First adapt the most sensitive modes while *all* grid assignments can change.
    start=time.monotonic()
    path=[(v,0) for v in np.geomspace(.000025,.004,6 if quick else 14)]
    if quick:seq=np.r_[.0005,.0015,.003,.006,.012,.02,.032,.05,.08,.12,.17,.24,.34,.47,.63,.82,1.]
    else:seq=np.r_[np.geomspace(.0002,.015,18),np.linspace(.018,.075,14),np.linspace(.08,.2,13),np.linspace(.21,.5,13),np.linspace(.525,1,13)]
    path.extend([(.004*(1+j*50)**.78,j) for j in seq])
    for k,(p,j) in enumerate(path):
        F.seal(x,j,order)
        F.penalty.fill_(p)
        F.ste.fill_(.012 if .01<j<.75 else 0.)
        x=run(x,(125 if quick else 285) if j<1 else (950 if quick else 2200))
        if k%3==0 or j==1:
            val=float(F.value_grad(x)[2].sqrt())
            print(name,k+1,len(path),'penalty',round(p,6),'lock',round(j,5),'mHa',val*1000,'time',round(time.monotonic()-start,1),flush=True)
    a,q=F.split(x)
    w=cpu(q.square()).astype(float)
    z=np.rint(cpu(a).astype(float)*(64/np.pi)).astype(np.int64)%128
    u=decode_on(z,E)
    e,pen=calc(u,w,M)
    np.savez(name+'.npz',angle_words=z,w=w,bits=7,tree_edges=E,progress=1.)
    print('EXACT GRID',name,e*1000,pen,'GPU reserved',t.cuda.max_memory_reserved(),flush=True)
    return e
if __name__=='__main__':
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    for job in sys.argv[1:]:optimize(*job.split(':'))
