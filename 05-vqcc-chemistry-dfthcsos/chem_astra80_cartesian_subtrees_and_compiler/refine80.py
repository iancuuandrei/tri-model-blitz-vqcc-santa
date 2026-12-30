# SPDX-License-Identifier: Apache-2.0
"""Restart the best prototypes with continuous canonical bounds and a tighter preconditioner."""
from cartesian import *

def train(case,tag,steps):
    u,w,o,e=source(case);M=np.load('cache/M.npy',mmap_mode='r')
    meta={'canonical_bounds':True};norm=np.vdot(M,M)
    if tag.startswith('T5'):
        e,meta['cluster_initial'],meta['cluster_final']=physical_tree(e,M)
    u,w,order=assign_rows(u,w,e,tag)
    ch=Chart(u,w,e,tag)
    ch.lo=ch.lo.clip(-32*step,31*step);ch.hi=ch.hi.clip(-32*step,31*step)
    ch.x=ch.x.clip(ch.lo,ch.hi);ch.bounded=True
    num=calls=0
    for stage,it in enumerate(steps,3):
        base=ch.x.copy();u,tape=forward(base[ch.id],e)
        w=exact_refit(u,w,M,3)
        stiff=ch.pull(stiffness(u,w)[:,None]*tape[2]**2)
        scale=1./np.sqrt(stiff.clip(1.e-6))
        def fun(z):
            f,g=loss((base+scale*z)[ch.id],e,w,M,norm)
            return f*1.e5,ch.pull(g)*scale*1.e5
        from scipy.optimize import Bounds
        bnd=Bounds((ch.lo-base)/scale,(ch.hi-base)/scale)
        sol=minimize(fun,np.zeros_like(base),jac=True,method='L-BFGS-B',bounds=bnd,
            options=dict(maxiter=it,ftol=1.e-13,gtol=1.e-8,maxcor=14,maxls=15))
        ch.x=(base+scale*sol.x).clip(ch.lo,ch.hi)
        num+=int(sol.nit);calls+=int(sol.nfev);meta['stop']=str(sol.message)
        if stage in [4,6,8,10] or stage==len(steps)+2:
            checkpoint(case,tag,ch,w,o,order,num,calls,stage,meta)
        del sol
        gc.collect()
if __name__=='__main__':
    for tag in sys.argv[1].split(','):
        for case in sys.argv[2].split(','):
            train(case,tag,list(map(int,sys.argv[3].split(','))))
    check()
