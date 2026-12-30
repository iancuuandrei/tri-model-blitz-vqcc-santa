# SPDX-License-Identifier: Apache-2.0
"""Lock the stiffest shared variables first, refit W and adapt remaining angles."""
from measure import *
from scipy.optimize import Bounds
def lock(case,tag):
    name=f'{case}_{tag}_6';state=np.load('chem/'+name+'.npz')
    e=state['tree'];w=state['w'];order=state['order']
    u,v,_,_=source(case);v=v.reshape(-1,v.shape[-1])[order].reshape(v.shape)
    ch=Chart(u[order],v,e,tag);M=np.load('cache/M.npy',mmap_mode='r')
    ch.x=ch.pull(state['t'])/ch.pull(np.ones_like(state['t']))
    assert abs(ch.x[ch.id]-state['t']).max()<1.e-12
    ch.lo=ch.lo.clip(-32*step,31*step);ch.hi=ch.hi.clip(-32*step,31*step)
    norm=np.vdot(M,M);mask=np.zeros(ch.sz,bool);nit=0;nfev=0
    for frac in [.15,.33,.55,.78,.92]:
        u,tape=forward(ch.x[ch.id],e);w=exact_refit(u,w,M,3)
        stiff=ch.pull(stiffness(u,w)[:,None]*tape[2]**2)
        mask[np.argsort(-np.where(mask,np.inf,stiff))[:int(ch.sz*frac)]]=True
        ch.x[mask]=np.rint(ch.x[mask]/step)*step
        free=~mask;scale=1./np.sqrt(stiff[free].clip(1.e-6))
        base=ch.x.copy()
        def fun(z):
            t=base.copy();t[free]+=scale*z
            f,g=loss(t[ch.id],e,w,M,norm)
            return f*1.e5,ch.pull(g)[free]*scale*1.e5
        bd=Bounds((ch.lo[free]-base[free])/scale,(ch.hi[free]-base[free])/scale)
        sol=minimize(fun,np.zeros_like(scale),jac=True,method='L-BFGS-B',bounds=bd,options=dict(maxiter=12,maxcor=10,ftol=1.e-13))
        ch.x[free]+=scale*sol.x
        nit+=sol.nit;nfev+=sol.nfev
    # Keep these receipts separate from the independent continuous runs.
    q=ch.quant();W=exact_refit(decode(q,e),w,M,5);y=tensor(decode(q,e),W)
    d=density(base_h(),lambda v:(y@v)@y,steps=250)
    o=-(y@d).reshape(W.shape[0],-1)
    h=base_h()-unpack(o.ravel()@y)
    one=one_grid(h,e,share=.14,inner=18)
    x=np.vstack([one,q])
    x=plant(x,e,high_label((len(x)+15)//16,5)[np.arange(len(x))//16])
    assert not np.any((x[76:]^q)&63)
    v=metrics(x,e,W,o,rawref())
    file=f'chem/{name}_progressive.npz'
    np.savez(file,angle_words=x,tree_edges=e,W=W,H2_I=o+W.sum(1))
    result=dict(case=case,tag=tag,nit=nit,nfev=nfev,peak=check(),quantized=v,locked=file,sha256=sha(file))
    save('results/progressive_'+name+'.json',result);print(result,flush=True)
if __name__=='__main__':
    for c in ['R11B','B28']:
        for tag in ['T5_T1','T5_T4_3_1']:lock(c,tag)
