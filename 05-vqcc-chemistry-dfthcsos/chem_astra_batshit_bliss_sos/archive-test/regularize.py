# SPDX-License-Identifier: Apache-2.0
"""Regularized continuous and discrete fits on products of unit spheres."""
from qat import *
def regstage(src,out,k,steps,eps=1.e-5,reg='l1'):
    z=np.load(src+'.npz');w=gpu(z['w']);u=norm(gpu(z['u']))
    f=np.load('reference.npz')
    F=Fit(f['v'],w.shape)
    def penalty(u,w,z,y):
        if reg=='l1':
            sm=(w.square()+eps**2).sqrt()
            l1=sm.sum(1,True)-eps*w.shape[1]
            return .25*k*l1.square().sum(),0.,.5*k*(w/sm)*l1
        if reg=='cone':
            s=w.sum(1,True).sign()
            neg=(s*w).clamp(max=0)
            return .5*k*neg.square().sum(),0.,k*neg*s
        raise ValueError(reg)
    F.reg=penalty
    def report(x,tick):
        u,w=F.split(x)
        print(out,tick,'upper l1 contribution',float(w.abs().sum(1).square().sum()*.25),flush=True)
        save(F,x,out)
    print(src,out,reg,k,eps,steps)
    x=train(F,asvec(u,w),steps=steps,hist=10,eps=.0005,report=1000,callback=report)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name())
    regstage('r3','sparse3',1.8e-7,4100,2.e-5)
    regstage('sparse3','sparse3b',4.5e-7,3900,9.e-6)
    for bits in (10,9,11):
        trial('sparse3b','l3b_'+str(bits),bits,False,110,530,7.e-8)
    regstage('r10','sparse10',2.5e-7,3800,1.3e-5)
    for bits in (10,9,11):
        trial('sparse10','l10_'+str(bits),bits,False,100,480,5.e-8)
