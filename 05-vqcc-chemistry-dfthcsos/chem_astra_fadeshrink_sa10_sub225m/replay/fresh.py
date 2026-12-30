# SPDX-License-Identifier: Apache-2.0
"""Fresh factorization from the official Hamiltonian. No input factor or tree."""
from shrink import *
from initialize import overparam_psd_init
from dual import minimum
class Cone(Fit):
    def __init__(self,M,shape,mask=None):
        super().__init__(M,shape)
        self.fade=gpu(np.zeros(shape) if mask is None else mask)
        self.mu=gpu(0.)
    def value_grad(self,x):
        a,q=self.split(x)
        w=q*q
        val,g,e=super().value_grad(asvec(a,w))
        gu,gw=self.split(g)
        add=self.mu*self.fade*w
        return val+.25*(w*add).sum(),asvec(gu,2*q*(gw+.5*add)),e
    def pre(self,x,eps=.002):
        a,q=self.split(x)
        w=q*q
        r,b,c=self.r,self.b,self.c
        z,y=self.forward(norm(a),w)
        gram=(y@y.T).reshape(r,c,r,c).diagonal(dim1=0,dim2=2).permute(2,0,1)
        mu=(w@gram*w).sum(-1,True).clamp(min=0.)
        hv=2*mu
        hw=4*w*(gram.diagonal(dim1=1,dim2=2).unsqueeze(1)+1.5*self.mu*self.fade)
        return (a.square().sum(-1,True)/(hv+eps*hv.mean().clamp(min=1e-10)),1./(hw+eps*hw.mean().clamp(min=1e-10)))
    def h0(self,g,pre):
        a,q=self.split(g)
        return asvec(a*pre[0],q*pre[1])
def cone_step(M,u,w,count,tag,B=None,C=None):
    if B is not None:
        db,dc=exact_drop_masks(u,w,M,B,C)
        mask=db[:,:,None]|dc[:,None,:]
    else:mask=None
    F=Cone(M,w.shape,mask)
    x=asvec(gpu(u),gpu(np.sqrt(np.maximum(w,0.))))
    if B is not None:
        for mu in (1.e-4,.001,.012,.14,1.0):
            F.mu.fill_(mu)
            x=train(F,x,steps=145,update=145,hist=10,eps=.006,report=145)
        a,q=F.split(x)
        u=cpu(norm(a)).astype(float);w=cpu(q.square()).astype(float)
        u=np.stack([r[~m] for r,m in zip(u,db)])
        w=np.stack([wr[~mb][:,~mc] for wr,mb,mc in zip(w,db,dc)])
        print('post cut',w.shape,calc(u,w,M),flush=True)
        F=Cone(M,w.shape)
        x=asvec(gpu(u),gpu(np.sqrt(w)))
    x=train(F,x,steps=count,update=160,hist=15,eps=.006,report=800)
    a,q=F.split(x)
    return savevw(tag,cpu(norm(a)),cpu(q.square()),M)
def seed_run():
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    print('GPU',t.cuda.get_device_name(),t.__version__,t.cuda.mem_get_info(),flush=True)
    M=np.load('reference.npz')['v']
    u,w=overparam_psd_init(9,186,56,M,seed=42)
    u,w=cone_step(M,u,w,5600,'fresh186')
    for b,c,steps in [(155,52,2400),(139,50,2400),(127,48,6400)]:
        u,w=cone_step(M,u,w,steps,'fresh'+str(b),b,c)
    print('peak',t.cuda.max_memory_allocated(),flush=True)
    return u,w
if __name__=='__main__':seed_run()
