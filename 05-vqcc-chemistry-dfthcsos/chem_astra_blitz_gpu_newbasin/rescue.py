# SPDX-License-Identifier: Apache-2.0
"""Locally refit projectors added to a frozen angular codebook."""
from expand import *
def local(src,name,first=145,alpha=1e-7,steps=1100,switches=8):
    f=np.load('reference.npz')
    init=np.load(src+'.npz')
    b=int(init['bits'])
    d=np.load('density.npy')
    D=gpu(d)
    ww=init["w"].astype(float)
    R,B,C=ww.shape
    w=gpu(ww)
    proj=pack(d)/np.linalg.norm(d)
    F=Angles(f['v']+.00187*np.outer(proj,proj),w.shape,b)
    F.reg=make_reg(D,alpha,.00004)
    print('local',src,name,w.shape,flush=True)
    z=init['angle_words']
    a=gpu((z-2**b*(z>2**(b-1)))*F.step)
    x=asvec(a,w)
    F.mask[:,:first]=0
    x=train(F,x,steps=steps,hist=10,eps=.001,report=500)
    for frac in [(.15+(i/(switches-1))**1.4*.85) for i in range(switches)]:
        F.freeze(x,1.-(1.-frac)*(B-first)/B)
        x=train(F,x,steps=140 if frac<1. else 440,hist=8,eps=.001,report=500)
    a,w=F.split(x)
    u=F.forward_angles(a)[0]
    print('proxy',float(norm_proxy(u,w,D)),flush=True)
    np.savez(name+'.npz',u=cpu(u),angle_words=words(cpu(a).astype(float),b),w=cpu(w),bits=b,progress=1.)
if __name__=='__main__':
    local('grow8','r8')
    local('grow8','r8p',first=117,steps=1500,switches=15)
    grow('q8fine','growth',B=171,C=54,count=600)
    local('growth','r8x',alpha=7e-7)
