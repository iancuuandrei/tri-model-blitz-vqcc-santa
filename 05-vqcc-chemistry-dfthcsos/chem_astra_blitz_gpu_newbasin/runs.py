# SPDX-License-Identifier: Apache-2.0
from fit import *
def stage(name,shape,seednum,steps,eps,hist=10,init=None):
    f=np.load('reference.npz')
    if init is None:u,w=seed(f,*shape,seednum)
    else:
        z=np.load(init+'.npz')
        u,w=z['u'],z['w']
    print(name,w.shape,steps,eps)
    F=Fit(f['v'],w.shape)
    x=asvec(gpu(u),gpu(w))
    x=train(F,x,steps=steps,hist=hist,eps=eps,report=1000,callback=lambda v,k: save(F,v,name))
    print(name,'peak',t.cuda.max_memory_allocated())
if __name__=='__main__':
    stage('a2',None,0,18000,.0004,12,'a')
    stage('b',(10,145,54),31,10500,.0015)
    stage('c',(8,127,54),22,9500,.0015)
    stage('d',(9,111,44),54,7000,.002)
    stage('e',(7,135,54),65,7000,.002)

