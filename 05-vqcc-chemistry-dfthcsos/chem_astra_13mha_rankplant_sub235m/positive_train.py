# SPDX-License-Identifier: Apache-2.0
"""Fresh positive square fit on the checked input, with CUDA graph replay."""
from fit import *
from positive import overparam_psd_init,exact_drop_masks,residual_boost_addc,exact_error2

class Cone(Fit):
    def __init__(self,v,shape):
        super().__init__(v,shape)
        self.fade=gpu(np.zeros(shape))
    def value_grad(self,x):
        u,q=self.split(x)
        w=q*q
        loss,grad,err=super().value_grad(asvec(u,w))
        gu,gw=self.split(grad)
        loss=loss+.25*(self.fade*w.square()).sum()
        return loss,asvec(gu,2*q*(gw+.5*self.fade*w)),err
    def pre(self,x,eps):
        u,q=self.split(x)
        w=q*q
        z,y=self.forward(norm(u),w)
        r,b,c=self.r,self.b,self.c
        gram=(y@y.T).view(r,c,r,c).diagonal(dim1=0,dim2=2).permute(2,0,1)
        mu=(w@gram*w).sum(-1,True).clamp(min=0.)
        hv=2*mu
        hw=4*w*gram.diagonal(dim1=1,dim2=2)[:,None,:]+3*self.fade*w
        return u.square().sum(-1,True)/(hv+eps*hv.mean()),1./(hw+eps*hw.mean())
    def h0(self,g,pre):
        gu,gq=self.split(g)
        return asvec(gu*pre[0],gq*pre[1])

def phase(v,u,w,steps,name,mask=None):
    f=Cone(v,w.shape)
    x=asvec(gpu(u),gpu(np.sqrt(w.clip(min=1.e-20))))
    if mask is not None:
        for mu in [.0004,.006,.08,1.]:
            f.fade.copy_(gpu(mask*mu))
            x=train(f,x,steps=140,hist=10,eps=.01,report=140,update=140)
    if steps:
        x=train(f,x,steps=steps,hist=14,eps=.008,report=1000,update=200)
    a,q=f.split(x)
    u=cpu(norm(a)).astype(float)
    u/=np.linalg.norm(u,axis=2,keepdims=True)
    w=cpu(q).astype(float)**2
    if name:
        err=exact_error2(u,w,v)
        print(name,w.shape,'FP64 e2 mHa',err*1000,flush=True)
        np.savez(name+'.npz',V=u,W=w,err2=err)
    return u,w

def run():
    t.manual_seed(42)
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    with np.load('reference.npz') as f:v=f['v']
    if '--deterministic' in sys.argv:t.use_deterministic_algorithms(True)
    u,w=overparam_psd_init(9,220,60,v,42)
    t.use_deterministic_algorithms(False)
    t.backends.cuda.matmul.allow_tf32=False
    u,w=phase(v,u,w,5000,'stage0')
    for B,C in [(195,56),(172,53),(154,50),(140,48),(132,46),(127,45)]:
        db,dc=exact_drop_masks(u,w,v,B,C)
        u,w=phase(v,u,w,0,None,db[:,:,None]|dc[:,None,:])
        u=u[~db].reshape(9,B,76)
        w=np.stack([w[r][np.ix_(~db[r],~dc[r])] for r in range(9)])
        u,w=phase(v,u,w,1800 if B>127 else 9000,f'cone_{B}_{C}')
    u,w=residual_boost_addc(u,w,v,3)
    u,w=phase(v,u,w,9000,'cone_127_48')
if __name__=='__main__':run()
