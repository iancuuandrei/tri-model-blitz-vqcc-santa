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
