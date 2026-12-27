# SPDX-License-Identifier: Apache-2.0
"""Regularized fitting with density-guided SOS offset and exact column gauges."""
from fit import *
from dual import pack
def sparse(u,w,D,steps=400):
    # Right orthogonal gauge of the factors. Polar-projected gradient via Cayley.
    a=1-(u@D*u).sum(-1)
    mat=t.cat((w,(a.unsqueeze(1)@w)),dim=1)
    r,b,c=mat.shape
    eye=t.eye(c,device=device,dtype=mat.dtype).expand(r,c,c)
    cost=lambda m:(m.abs().sum(1).square()).sum(-1)*.25
    lr=.002*t.ones(r,1,1,device=device,dtype=mat.dtype)
    for k in range(steps):
        eps=.002*(.01**(k/steps))
        h=(mat.square()+eps**2).sqrt()
        grad=.5*(mat/h)*h.sum(1,True)
        M=mat.mT@grad
        skew=M-M.mT
        delta=t.linalg.solve_ex(eye+.5*lr*skew,eye-.5*lr*skew)[0]
        trial=mat@delta
        ok=(cost(trial)<cost(mat)).view(-1,1,1)
        mat=t.where(ok,trial,mat)
        lr=t.where(ok,1.08*lr,.5*lr).clamp(min=1e-8,max=.01)
    return mat[:,:-1].contiguous()
def norm_proxy(u,w,D):
    a=1-(u@D*u).sum(-1)
    return .25*(w.abs().sum(1)+(a.unsqueeze(1)@w).squeeze(1).abs()).square().sum()
def make_reg(D,alpha,eps):
    def reg(u,w,z,y):
        ud=u@D
        a=1-(ud*u).sum(-1,True)
        sw=a.mT@w
        wb=(sw.square()+eps**2).sqrt()
        absw=(w.square()+eps**2).sqrt()
        l1=wb+absw.sum(1,True)
        k=.5*alpha*l1
        dw=k*(w/absw+a*(sw/wb))
        da=w@(k*(sw/wb)).mT
        return .25*alpha*l1.square().sum(),-2*da*ud,dw
    return reg
def fitreg(name,src,stages,shift=.0019,init=True):
    d=np.load('density.npy')
    D=gpu(d)
    f=np.load('reference.npz')
    t0=np.load(src+'.npz')
    u,w=gpu(t0['u']),gpu(t0['w'])
    proj=pack(d)/np.linalg.norm(d)
    F=Fit(f['v']+shift*np.outer(proj,proj),w.shape)
    print(name,src, w.shape,'before',float(norm_proxy(u,w,D)),flush=True)
    for count,alpha,smooth,eps in stages:
        if init:
            w=sparse(u.double(),w.double(),D.double(),240).float()
            print('reg',alpha,smooth,eps,'sparse',float(norm_proxy(u,w,D)),flush=True)
        F.reg=make_reg(D,alpha,smooth)
        def record(x,k):
            gu,gw=F.split(x)
            print('lambda proxy',float(norm_proxy(norm(gu),gw,D)),flush=True)
            save(F,x,name)
        x=train(F,asvec(u,w),steps=count,hist=10,eps=eps,report=1000,callback=record)
        u,w=F.split(x)
        u=norm(u)
    print('done',name)
if __name__=='__main__':
    fitreg('br','b',[(2500,7.e-7,.00045,.003),(4500,2.e-7,.00012,.002),(3200,5.e-8,.00005,.001)])

