# SPDX-License-Identifier: Apache-2.0
"""Signed continuous optimization in packed coordinates, from the cold seed only."""
from solve import *
from dual import makeY
from refine import tilted_offset,correct,metrics

def setup():
    t.manual_seed(8731)
    t.use_deterministic_algorithms(True)
    t.backends.cuda.matmul.allow_tf32=False
    print('device',t.cuda.get_device_name(),t.__version__,t.cuda.mem_get_info(),flush=True)
    t.cuda.set_per_process_memory_fraction(.29)
    f=np.load('reference.npz')
    return f['v'],f['a'],float(f['g0']),pack(np.load('density.npy'))
def describe(w):
    a=abs(w).sum(1);s=abs(w.sum(1));m=(a-s)*.5
    return dict(norm=float(np.linalg.norm(w)),neg=float(np.mean(w<0)),l1=float(a.sum()),maxw=float(abs(w).max()),
        minority=float(m.sum()),excess=float(np.sum(m*(m+1.465*s))))
class Penalty:
    """Proxy for mixed-sign excess over the trace bound on LCU lambda.
    The price is zero for a sign-coherent column in either orientation.
    """
    def penalties(self):
        self.rate=gpu([.0004,.00004,1e-8,1.e-4])
        self.reg=self.regularizer
    def regularizer(self,u,w,z,y):
        k,l2,l1,tau=self.rate.unbind()
        wa=(w.square()+tau.square()).sqrt()
        s=w.sum(1,True)
        a=wa.sum(1,True)
        sa=(s.square()+1.e-12).sqrt()
        term=a+.465*sa
        val=k/16*(term.square()-1.465**2*sa.square()).sum()+l2*.25*w.square().sum()
        wgrad=k/8*(term*w/wa+(.465*term-1.465**2*sa)*s/sa)+l2*.5*w
        ua=(u.square()+4.e-7).sqrt()
        return val+l1*.25*ua.sum(),.25*l1*u/ua,wgrad
    def inverse(self,w,gram,eps):
        k,l2,_,tau=self.rate.unbind()
        wa=(w.square()+tau.square()).sqrt()
        term=wa.sum(1,True)+.465*abs(w.sum(1,True))
        # Diagonal positive cost for directions approaching the L1 cusp.
        damp=(k/8)*term*(1.-w.abs()/wa)/wa+l2*.5+eps
        blocks=gram[:,None]+t.diag_embed(damp)
        fact=t.linalg.cholesky_ex(blocks)
        assert not bool(fact.info.any())
        return t.cholesky_inverse(fact.L)
    def h0(self,g,pre):
        a,b=self.split(g)
        return asvec(pre[0]*a,(pre[1]@b.unsqueeze(-1)).squeeze(-1))
class Signed(Penalty,Fit):
    def __init__(self,v,shape):
        Fit.__init__(self,v,shape)
        self.penalties()
    def pre(self,x,eps):
        a,w=self.split(x)
        z,y=self.forward(norm(a),w)
        y=y.view(self.r,self.c,-1)
        gram=y@y.mT
        mu=(w@gram*w).sum(-1,True).clamp(min=1e-12)
        return a.square().sum(-1,True)/(2*(mu+eps*mu.mean())),self.inverse(w,gram,eps)
def measure(U,W,M,A,G,D,name,prices=(.39,.25,.5)):
    Y=makeY(U,W)
    recs=[]
    for price in prices:
        o=tilted_offset(A,Y,D,price,100)
        R,O,H=correct(W,o,A,Y,G)
        actual=makeY(U,R)
        row=metrics(H,G,R,O,np.linalg.eigh(H)[1].T,np.linalg.norm(actual.T@actual-M))
        row.update(tilt=price,**describe(R))
        recs.append((row,R,O))
        print('continuous',row,flush=True)
    row,R,O=min(recs,key=lambda x:(max(0.,x[0]['lambda_eff']-46.88),x[0]['error_2']))
    np.savez(name+'.npz',V=U,W=R,O=O)
    Path(name+'.json').write_text(json.dumps([r[0] for r in recs],indent=2))
    return R,O

def learn(stages,src='cold',name='fit'):
    M,A,G,D=setup()
    start=time.monotonic()
    f=np.load(src+'.npz')
    U=f['V']; W=f['W']
    Dn=D/np.linalg.norm(D)
    F=Signed(M+.00232*np.outer(Dn,Dn),W.shape)
    x=asvec(gpu(U),gpu(W))
    prev=None
    for phase,(steps,eps,k,l2,l1,tau) in enumerate(stages):
        F.rate.copy_(gpu([k,l2,l1,tau]))
        if prev!=eps:
            run=solver(F,x,hist=13,eps=eps)
            prev=eps
        for it in range(0,steps,800):
            x=run(x,min(steps-it,800))
            val,_,err=F.value_grad(x)
            u,w=F.split(x)
            U=cpu(norm(u)).astype(float);W=cpu(w).astype(float)
            print('progress',phase,it+min(steps-it,800),'mHa',round(float(err.sqrt())*1e3,5),'loss',float(val),
                describe(W),'s',round(time.monotonic()-start,1),'res',t.cuda.max_memory_reserved(),flush=True)
            assert np.isfinite(float(val))
        U/=np.linalg.norm(U,axis=-1,keepdims=True)
        np.savez(name+str(phase)+'.npz',V=U,W=W)
    measure(U,W,M,A,G,D,name+'-continuous')
    print('peak',t.cuda.max_memory_reserved(),flush=True)
stages=[
  (1600,.0015,.0006,.00015,1.e-8,2.e-4),
  (2400,.0005,.00025,.000035,5.e-9,3.e-5),
  (3200,.00022,.00011,.000013,2.e-9,5.e-6),
  (4000,.00012,.00007,.000006,8.e-10,1.e-6),
  (4800,.00007,.00005,.000002,4.e-10,2.e-7),
  (4800,.00004,.000035,.000001,2.e-10,8.e-8)]
if __name__=='__main__':learn(stages)
