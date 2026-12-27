# SPDX-License-Identifier: Apache-2.0
"""Sensitivity-ordered continuation. Keep the lightly weighted leaves available for compensation."""
import time,sys
import numpy as np
from train import arr,step,exact,decode,problem,Objective,amplitude,pack
from rank2 import Grid

def optimize(source,out,stages=28,power=.52,steps=80,reg=1.e-8):
    z=np.load(source)
    t,w,e=z['t'],z['w'],z['edges']
    ref=problem()['G'];G=arr(ref); grid=Grid(e,G)
    free=np.ones_like(t,bool)
    st=time.time()
    for k in range(stages):
        p=pack(decode(t,e)); x=w.transpose(0,2,1)@p
        z2=np.sum((w@x)**2,axis=-1,keepdims=True)
        a=amplitude(t,e)
        priority=np.sqrt(z2)*np.abs(a)
        distance=np.abs(t/step-np.rint(t/step))
        keys=(distance+.01)/np.maximum(priority,1.e-10)**power
        keys[~free]=np.inf
        take=int(free.sum()-round(t.size*(1-(k+1)/stages)**1.05))
        idx=np.argpartition(keys.ravel(),take-1)[:take]
        free.ravel()[idx]=False
        t[~free]=np.rint(t[~free]/step)*step
        obj=Objective(G,t,w,e,free,0.,reg)
        tn,w,it,f=obj.fit(steps)
        t=np.where(free,tn,t)
        print(k,'free',free.sum(),'mHa',f*1000,'time',time.time()-st,flush=True)
    np.savez(out+'_qat.npz',w=w,t=t,edges=e)
    print('post',exact(decode(t,e),w,ref),flush=True)
    from rank2 import optimize as discrete
    discrete(out+'_qat.npz',out+'_grid.npz',6,16,115,list(range(15)),0.)
if __name__=='__main__': optimize(*sys.argv[1:])
