# SPDX-License-Identifier: Apache-2.0
"""Positive sphere fit with one damped Gram solve per projector."""
from fresh import *
class LocalCone(Cone):
    def pre(self,x,eps=.003):
        a,q=self.split(x)
        w=q*q
        r,b,c=self.r,self.b,self.c
        z,y=self.forward(norm(a),w)
        y=y.view(r,c,-1)
        gram=y@y.mT
        mu=(w@gram*w).sum(-1,True).clamp(min=0.)
        hv=2*mu
        hw=4*w*gram.diagonal(dim1=1,dim2=2).unsqueeze(1)
        low=eps*hw.mean().clamp(min=1e-10)
        blocks=4*(q.unsqueeze(3)*q.unsqueeze(2))*gram[:,None]
        # Damping in the row metric, to limit the cost of nearly parallel projectors.
        blocks.diagonal(dim1=-2,dim2=-1).add_(.045*hw+low)
        inv=t.linalg.cholesky_ex(blocks)
        assert not bool(inv.info.any())
        return (a.square().sum(-1,True)/(hv+eps*hv.mean().clamp(min=1e-10)),t.cholesky_inverse(inv.L))
    def h0(self,g,pre):
        a,q=self.split(g)
        return asvec(a*pre[0],(pre[1]@q.unsqueeze(-1)).squeeze(-1))
def relax(M,u,w,count,tag,eps=.0035):
    F=LocalCone(M,w.shape)
    x=asvec(gpu(u),gpu(np.sqrt(np.maximum(w,0.))))
    x=train(F,x,steps=count,update=80,hist=15,eps=eps,report=800)
    a,q=F.split(x)
    return savevw(tag,cpu(norm(a)),cpu(q.square()),M)
def run():
    t.manual_seed(6841)
    t.use_deterministic_algorithms(True)
    print('GPU',t.cuda.get_device_name(),t.__version__,t.cuda.mem_get_info(),flush=True)
    M=np.load('reference.npz')['v']
    u,w=loadvw('fresh127')
    u,w=relax(M,u,w,12000,'fit48',.004)
    u,w=relax(M,u,w,10000,'long48',.001)
    u,w=cone_step(M,u,w,800,'cut45',127,45)
    u,w=relax(M,u,w,12000,'fit45',.002)
    u,w=relax(M,u,w,8000,'long45',.00045)
    print('peak',t.cuda.max_memory_reserved())
if __name__=='__main__':run()
