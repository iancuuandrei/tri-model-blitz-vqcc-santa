"""Merge codebook entries across groups, then fit weights in the frame metric."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from mathframe import (N,D,unit,reference,sample,decode,encode,project,gram_error,metric,one_descent,
                       rotate_project,HERE,OFF)
from descent import loss_grad,gradient,word_opt

PREV=HERE.parent/'island_astra_real_femoco/submission_astra_femoco/submission.npz'

def merge_order(u,w,count):
    # The leading Gauss-Newton cost for replacing projector i by projector j
    # is proportional to ||b_i||² (1-<u_i,u_j>²), b_i = sum_k M_ik P_k.
    r,b,_=u.shape
    M=w@w.swapaxes(1,2)
    g=(u@u.swapaxes(1,2))**2
    importance=np.sum((M@g)*M,axis=-1).ravel()
    v=u.reshape(-1,N)
    pool=np.argsort(importance)[:max(180,min(len(v),4*count))]
    C=1.-(v[pool]@v.T)**2
    C*=importance[pool,None]
    C[pool[:,None]//b==np.arange(len(v))[None,:]//b]=np.inf
    ids=np.argsort(C.ravel())
    used=set(); moves=[]
    for ij in ids:
        i,j=divmod(int(ij),len(v))
        a=int(pool[i])
        if j in used or a in used:continue
        used.update((a,j));moves.append((a,j))
        if len(moves)>=count: break
    return moves

def share(z,moves):
    q=z.copy()
    for i,j in moves:
        q[i]=q[j]
    return q

def correct(t,u,w,nsteps=16,ridge=2e-5,eta=.025):
    """Project the residual on each group's P x Y tangent, take damped steps.

    Use a screened active set in w. Holding near-zero entries at zero keeps
    the L1 penalty small. The final acceptance is always recomputed in double.
    """
    p=project(u.astype(np.float32)); t=t.astype(np.float32)
    R,B,C=w.shape
    G=p@p.swapaxes(1,2)
    left=np.linalg.inv(G+.18*np.eye(B,dtype=np.float32))
    active=abs(w)>2.e-5
    cur=w.astype(np.float32)
    eye=np.eye(C,dtype=np.float32)
    hist=[]
    best=np.inf
    for step in range(nsteps+1):
        y=cur.swapaxes(1,2)@p
        x=y.reshape(-1,D)
        f=x.T@x-t
        err=float(np.sqrt(np.sum(f*f,dtype=np.float64)))
        hist.append(err)
        print('LS',step,err,'step',eta,flush=True)
        if err<best:
            best=err; track=cur.copy()
            if step>=nsteps:break
            gy=(x@f).reshape(R,C,D)
            raw=p@gy.swapaxes(1,2)
            right=np.linalg.inv(y@y.swapaxes(1,2)+ridge*eye)
            # Mask the gradient before and after the SPD preconditioner.
            direction=(left@(raw*active)@right)*active
            eta=min(eta*1.35,.20)
        else:
            eta*=.42
        cur=track-eta*direction
    return track.astype(float),hist

def fixed_gap(h0,g0,u,w,o,target=3.91522):
    # Interpolate w while holding the native offsets fixed, paying any
    # two-body change explicitly. Smaller root distance wins.
    def delta(s):
        return metric(h0,g0,u,w*s,o)[0]['E_gap']-target
    y0=delta(1.)
    for eps in (1.e-6,5.e-6,2.e-5,5.e-5,1.e-4,2.e-4,5.e-4,1.e-3):
        for s in (1.-eps,1.+eps):
            if y0*delta(s)<=0:
                x=brentq(delta,min(1,s),max(1,s),xtol=1.e-14)
                return w*x,o,x
    return w,o,1.

def evaluate(t,h0,g0,z,tree,bits,w,o,save=None):
    u=decode(z,tree,bits).reshape(*w.shape[:2],N)
    w,o,scale=fixed_gap(h0,g0,u,w,o)
    m,h,d,q=metric(h0,g0,u,w,o)
    one,metrics=one_descent(h,d,q,tree,bits,6)
    err=gram_error(t,u,w)
    m.update(metrics,error_2=err,scale=float(scale),bits=bits,shape=list(w.shape),
             codebook_size=len(np.unique(z,axis=0)))
    m["numeric_gates"]=bool(m["E_gap"]>3.914898 and m["Lambda"]>49. and m["E_gap"]<2*m["Lambda"]
                        and m["error_1"]<=.02 and m["error_2"]<=.02)
    print(m,flush=True)
    if save and m["numeric_gates"]:
        with np.load(OFF/'verifiers/dfthcsos/FeMoCo76o113e.fixed_shifts.npz') as a:
            np.savez(save,U=u,W=w,H2_I=o+w.sum(1),tree_edges=tree,bits=bits,angle_words=np.vstack([one,z]),
                     H1_I=a['H1_I'],Hsym_lower=a['Hsym_lower'])
    return m

def main():
    t,h,g=reference()
    _,w,o,tree=sample(PREV)
    raw=np.load(PREV)['angle_words'][N:]
    # Re-encode the previously certified 10-bit solution with MSB zero.
    z=encode(decode(raw,tree,10),tree,10)
    u=decode(z,tree,10).reshape(*w.shape[:2],N)
    moves=merge_order(u,w,40)
    out=dict(merge_order=moves,tries={})
    out['start']=evaluate(t,h,g,z,tree,10,w,o,'control.npz')
    for num in (1,4,12,24):
        inp=share(z,moves[:num])
        val=gram_error(t,decode(inp,tree,10).reshape(u.shape),w)
        out['tries'][str(num)]=val
        print('merge',num,val)
    n=next((x for x in (24,12,4,1) if out['tries'][str(x)]<.0208),1)
    inp=share(z,moves[:n])
    uu=decode(inp,tree,10).reshape(u.shape)
    wc,hist=correct(t,uu,w,nsteps=18,ridge=6e-5,eta=.022)
    out['fitted_merges']=n
    out['fit_history']=hist
    out['fit']=evaluate(t,h,g,inp,tree,10,wc,o,'fitted.npz')
    for i in [4,1,0]:
        if i>=n: continue
        if out['fit']['error_2']<.01848:break
        alt=share(z,moves[:i])
        out['fallback_'+str(i)]=evaluate(t,h,g,alt,tree,10,wc,o,f'fit_{i}.npz')
        if out['fallback_'+str(i)]['error_2']<.01848:break
    Path('fit.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':main()
