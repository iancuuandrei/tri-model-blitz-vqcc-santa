# SPDX-License-Identifier: Apache-2.0
"""Alternate shared GF(2) parity projection, sparse column rotation and Gram refitting."""
from qat import *
from rank import project,canonical,ranks
def cotrain(name,src,checks,start,strength,steps=560,smooth=.00002):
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
    F.reg=make_reg(D,strength,smooth)
    F.mask.zero_()
    z=project(init['angle_words'],b,start,checks).reshape(R,B,-1)
    u=gpu(from_words(z,b))
    a=gpu((z-2**b*(z>2**(b-1)))*F.step)
    w=sparse(u.double(),w.double(),D.double(),100).float()
    x=asvec(a,w)
    print('fit',name,src,'checks',checks,'start',start,'alpha',strength,'projection error',float(F.value_grad(x)[2].sqrt()),flush=True)
    x=train(F,x,steps=steps,hist=10,eps=.001,report=1000)
    a,w=F.split(x)
    print('lambda proxy',float(norm_proxy(u,w,D)),'rank without onebody',sum(ranks(canonical(z,b),b)),flush=True)
    np.savez(name+'.npz',u=cpu(u),angle_words=z,w=cpu(w),bits=b,progress=1.,start=start,checks=checks)
if __name__=='__main__':
    for checks,start,strength in [(0,15,2e-6),(1,7,1.e-6),(2,7,8.e-7),(3,7,6.e-7),(4,7,4.e-7),(4,5,4.e-7)]:
        cotrain('par%d-%d'%(checks,start),'r8',checks,start,strength)
