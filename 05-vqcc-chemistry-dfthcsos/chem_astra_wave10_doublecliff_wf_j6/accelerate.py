# SPDX-License-Identifier: Apache-2.0
"""Shared orbital preconditioning and a signed continuation, with mixed-sign price."""
from train import *
from seed import initialize
from initialize import exact_drop_masks
import gc
class Global(Signed):
    def pre(self,x,eps):
        a,w=self.split(x)
        u=norm(a)
        z,y=self.forward(u,w)
        y=y.view(self.r,self.c,-1)
        gram=y@y.mT
        A=(w@y).flatten(0,1)
        U=u.flatten(0,1)
        K=(A@A.T)*(U@U.T)
        diag=K.diagonal()
        diag.add_(.024*diag+.00055*diag.mean())
        P=t.cholesky_inverse(t.linalg.cholesky(K))*.5
        length=a.norm(dim=-1).flatten()
        P*=length[:,None]*length[None,:]
        return P,self.inverse(w,gram,eps),U
    def h0(self,g,pre):
        a,b=self.split(g)
        P,Q,U=pre
        du=P@a.view(-1,n)
        du=du-(du*U).sum(-1,True)*U
        return asvec(du,(Q@b.unsqueeze(-1)).squeeze(-1))
class Fast(Global):
    """IRLS-style damping makes a sign change affordable even near zero."""
    def inverse(self,w,gram,eps):
        k,l2,_,tau=self.rate.unbind()
        wa=(w.square()+tau.square()).sqrt()
        term=wa.sum(1,True)+.465*abs(w.sum(1,True))
        damp=(k/8)*term/wa+l2*.5+eps
        blocks=gram[:,None]+t.diag_embed(damp)
        fact=t.linalg.cholesky_ex(blocks)
        assert not bool(fact.info.any())
        return t.cholesky_inverse(fact.L)

def fit(target,U,W,stages,name,cls=Fast):
    start=time.monotonic()
    F=cls(target,W.shape)
    x=asvec(gpu(U),gpu(W))
    prev=None
    for phase,(steps,eps,k,l2,l1,tau) in enumerate(stages):
        F.rate.copy_(gpu([k,l2,l1,tau]))
        if prev!=eps:
            run=solver(F,x,hist=15,eps=eps)
            prev=eps
        for it in range(0,steps,800):
            x=run(x,min(steps-it,800))
            val,_,err=F.value_grad(x)
            u,w=F.split(x)
            U=cpu(norm(u)).astype(float);W=cpu(w).astype(float)
            print(name,phase,it+min(steps-it,800),'mHa',round(float(err.sqrt())*1e3,5),'loss',float(val),
                describe(W),'s',round(time.monotonic()-start,1),'res',t.cuda.max_memory_reserved(),flush=True)
            assert np.isfinite(float(val))
        U/=np.linalg.norm(U,axis=-1,keepdims=True)
        np.savez(name+str(phase)+'.npz',V=U,W=W)
    return U,W
def continue_from(src,name):
    M,A,G,D=setup()
    d=D/np.linalg.norm(D)
    target=M+.00232*np.outer(d,d)
    f=np.load(src+'.npz')
    U,W=fit(target,f['V'],f['W'],[
        (2400,.00045,6e-6,5e-6,4e-10,2e-5),
        (3200,.0003,8e-6,2e-6,3e-10,5e-6),
        (4000,.0002,2.e-5,7.e-7,1.e-10,8e-7),
        (4000,.00015,5.e-5,4.e-7,1.e-10,2e-7)],name)
    measure(U,W,M,A,G,D,name+'-continuous')
if __name__=='__main__':continue_from(*sys.argv[1:])
