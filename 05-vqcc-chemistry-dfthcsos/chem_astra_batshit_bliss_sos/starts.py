# SPDX-License-Identifier: Apache-2.0
"""Independent multi-start fits. The only numerical inputs are the official integrals and shifts."""
from fit import *
def stage(R,B,C,s,steps,name,eps=.001,source=None):
    f=np.load('reference.npz')
    if source:
        z=np.load(source+'.npz')
        u,w=z['u'],z['w']
    else:
        u,w=seed(f,R,B,C,s)
    print(name,w.shape,'seed',s,'eps',eps,flush=True)
    F=Fit(f['v'],w.shape)
    x=asvec(gpu(u),gpu(w))
    x=train(F,x,steps=steps,hist=10,eps=eps,report=1000,callback=lambda v,k:save(F,v,name))
    print('GPU peak',t.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    stage(9,127,56,303,9500,'r9')
    stage(10,150,56,355,7000,'r10')
    stage(3,381,138,442,8000,'r3')
