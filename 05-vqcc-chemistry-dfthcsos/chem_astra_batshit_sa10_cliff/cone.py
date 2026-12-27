# SPDX-License-Identifier: Apache-2.0
"""Drive the factors toward a common sign per column while retaining the two-body fit."""
from launch import *
from metrics import buildX,cost
from solve_sos import solve,select
def rotate_cone(w,steps=32):
    # Project onto the nonnegative cone followed by the Procrustes rotation
    # which perturbs the exact Gram by the least possible amount.
    y=w*t.where(w.sum(1,True)>=0.,1.,-1.)
    for _ in range(steps):
        U,_,V=t.linalg.svd(y.mT@y.relu(),full_matrices=False)
        y=y@(U@V)
    return y
def reg(p,x,mu,delta,kind):
    def penalize(u,w,z,y):
        if kind=='l1':
            q=(w.square()+delta**2).sqrt()
            a=q.sum(1,True)-delta*w.shape[1]
            return .25*mu*a.square().sum(),0.,.5*mu*(w/q)*a
        if kind=='slack':
            # Smooth one-sided L1 penalty on each column, weighted by its length.
            # Traces are oriented positively after each polar step.
            q=(w.square()+delta**2).sqrt()
            a=q.sum(1,True)-delta*w.shape[1];m=w.sum(1,True)
            return .25*mu*(a.square()-m.square()).sum(),0.,.5*mu*((w/q)*a-m)
        if kind=='nn':
            neg=w.clamp(max=0)
            return .5*mu*neg.square().sum(),0.,mu*neg
        raise ValueError(kind)
    p.reg=penalize
def checkpoint(p,x,name):
    u,w=p.split(x);u=norm(u)
    e=float(p.value_grad(x)[2].sqrt())
    print('stage',name,e,'L1',float(w.abs().sum(1).square().sum()*.25),'sign',float(w.sum(1).square().sum()*.25),'neg2',float(w.clamp(max=0).square().sum()),flush=True)
    save(p,x,name)
def cone(name,variant=0):
    z=np.load(name+'.npz');w=gpu(z['w']);u=norm(gpu(z['u']))
    f=np.load('reference.npz')
    p=Fit(f['v'],w.shape);w=rotate_cone(w,36)
    x=asvec(u,w)
    checkpoint(p,x,name+'_rot')
    sched=[('l1',1.8e-7,1.8e-5,2600),('slack',6.e-7,8.e-6,3200),('slack',2.2e-6,4.e-6,4600),('slack',8.e-6,1.e-6,3200)]
    if variant:sched=[('nn',.003,1e-5,3200),('nn',.025,1.e-5,3400),('nn',.3,1e-6,3800)]
    for k,(mode,mu,eps,it) in enumerate(sched):
        new=name+('_pos' if variant else '_s')+str(k)
        reg(p,x,mu,eps,mode)
        x=train(p,x,steps=it,hist=10,eps=.0005,report=1000)
        checkpoint(p,x,new)
    print('GPU peak',t.cuda.max_memory_allocated(),flush=True)
if __name__=='__main__':
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    for name in sys.argv[1:]:
        a,*b=name.split(':');cone(a,int(b[0]) if b else 0)

