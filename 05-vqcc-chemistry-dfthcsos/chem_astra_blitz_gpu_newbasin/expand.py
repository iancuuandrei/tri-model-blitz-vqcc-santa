# SPDX-License-Identifier: Apache-2.0
"""Add basis projectors greedily from preconditioned Gram residual gradients."""
from qat import *
def grow(src,name,B=159,C=54,count=2300,alpha=2.5e-7,bits=8):
    f=np.load('reference.npz')
    init=np.load(src+'.npz')
    b=bits
    d=np.load('density.npy')
    D=gpu(d)
    ww=init["w"].astype(float)
    uu=from_words(init["angle_words"],b)
    R,B0,C0=ww.shape
    w=gpu(ww)
    u=gpu(uu)
    proj=pack(d)/np.linalg.norm(d)
    target=f['v']+.00187*np.outer(proj,proj)
    print('growing',src,name,B,C,'from',ww.shape,flush=True)
    F=Fit(target,w.shape)
    if C<C0:
        z,y=F.forward(u,w)
        y=y.view(R,C0,-1)
        vals,p=t.linalg.eigh(y@y.mT)
        w=w@p[:,:,-C:]
        w=sparse(u.double(),w.double(),D.double(),250).float()
        F=Fit(target,w.shape)
    remaining=B-B0
    while remaining>0:
        m=min(remaining,7)
        z,y=F.forward(u,w)
        err=t.addmm(F.v,y.T,y,beta=-1.)
        g=(y@err).view(R,C,-1)
        yr=y.view(R,C,-1)
        val,p=t.linalg.eigh(yr@yr.mT)
        gg=(p.mT@g)/(val[...,None]+.0001).sqrt()
        val,p=t.linalg.eigh(gg@gg.mT)
        modes=p[:,:,-m:].mT@gg
        mat=t.index_select(modes/F.fac,-1,F.ix).reshape(-1,n,n)
        val,p=t.linalg.eigh(mat)
        uu=cpu(p[t.arange(len(p)),:,val.abs().argmax(-1)]).reshape(R,m,n)
        new=words(encode(uu.astype(float)),b)
        a=gpu(np.concatenate([init['angle_words'],new],axis=1)) if remaining==B-B0 else t.cat([a,gpu(new)],dim=1)
        u=t.cat([u,gpu(from_words(new,b))],dim=1)
        w=t.cat([w,w.new_zeros((R,m,C))],dim=1)
        remaining-=m
        F=Angles(target,w.shape,b)
        F.mask.zero_()
        F.reg=make_reg(D,alpha,.00004)
        x=asvec((a*((2*np.pi)/2**b)),w)
        x=train(F,x,steps=400 if remaining else count,hist=10,eps=.001,report=500)
        w=F.split(x)[1]
        print('proxy',float(norm_proxy(u,w,D)),flush=True)
        np.savez(name+'.npz',u=cpu(u),angle_words=cpu(a).astype(np.int64),w=cpu(w),bits=b,progress=1.)
if __name__=='__main__':
    grow('q8fine','grow8')
    grow('q8fine','grow8b',B=159,C=49,count=2100)
    grow('q8fine','grow8c',B=175,C=49,count=1800)
