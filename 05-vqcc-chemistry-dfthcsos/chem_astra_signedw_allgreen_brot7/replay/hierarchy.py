# SPDX-License-Identifier: Apache-2.0
"""A cold second fit with extra rows/copies removed via a continuation in L2 cost."""
from accelerate import *
class Fade(Fast):
    def __init__(self,M,shape,mask):
        self.mask=gpu(mask)
        self.fade=gpu(0.)
        super().__init__(M,shape)
    def regularizer(self,u,w,z,y):
        val,du,dw=super().regularizer(u,w,z,y)
        d=self.fade*self.mask*w
        return val+.25*(w*d).sum(),du,dw+.5*d
    def inverse(self,w,gram,eps):
        k,l2,_,tau=self.rate.unbind()
        wa=(w.square()+tau.square()).sqrt()
        term=wa.sum(1,True)+.465*abs(w.sum(1,True))
        damp=(k/8)*term/wa+l2*.5+eps+.5*self.fade*self.mask
        return t.cholesky_inverse(t.linalg.cholesky(gram[:,None]+t.diag_embed(damp)))
def cut(M,U,W,b,c):
    drop,dc=exact_drop_masks(U,W,M,b,c)
    mask=drop[:,:,None]|dc[:,None,:]
    F=Fade(M,W.shape,mask)
    F.rate.copy_(gpu([1.6e-5,3e-6,3e-10,4e-6]))
    x=asvec(gpu(U),gpu(W))
    run=solver(F,x,hist=11,eps=.00038)
    for weight in (.00005,.00035,.002,.013,.1,1.):
        F.fade.fill_(weight)
        x=run(x,190)
    u,w=F.split(x)
    U=cpu(norm(u)).astype(float);W=cpu(w).astype(float)
    U=np.stack([r[~m] for r,m in zip(U,drop)])
    W=np.stack([wr[~mb][:,~mc] for wr,mb,mc in zip(W,drop,dc)])
    print('cut',W.shape,describe(W),flush=True)
    return U,W
def run():
    M,A,G,D=setup();d=D/np.linalg.norm(D)
    target=M+.00232*np.outer(d,d)
    f=np.load('expanded.npz')
    U,W=f['V'],f['W']
    U,W=fit(target,U,W,[
        (1600,.0013,.00038,.0001,1.e-8,.0002),
        (2400,.00048,.00006,.00003,2.e-9,3e-5),
        (3200,.00028,.000015,.000005,5.e-10,6.e-6)],'wide')
    for b,c,steps in [(151,52,2400),(136,48,2400),(127,45,6400)]:
        gc.collect();t.cuda.empty_cache()
        U,W=cut(target,U,W,b,c)
        gc.collect();t.cuda.empty_cache()
        U,W=fit(target,U,W,[(steps,.00027,1.2e-5,.000003,6.e-10,5.e-6)],'cut'+str(b)+'_')
    U,W=fit(target,U,W,[(6400,.00017,1.5e-5,.000001,3.e-10,2.e-6),
               (4000,.00014,3.e-5,.0000005,1.5e-10,4.e-7)],'end')
    measure(U,W,M,A,G,D,'end-continuous')
    print('peak',t.cuda.max_memory_reserved(),flush=True)
if __name__=='__main__':run()
