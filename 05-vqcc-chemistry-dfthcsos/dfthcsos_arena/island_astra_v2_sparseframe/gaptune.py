"""Pick a scalar scale and native offsets without exceeding the two-body budget."""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,brentq
import json
from mathframe import (N,D,reference,sample,decode,metric,gram_error,one_descent,factors,OFF)
from refinal import price

def optimize(h0,g0,u,w,o,limit=95):
    v=u.reshape(-1,N)
    trace=w.sum(1)
    def fg(off):
        a=off.reshape(o.shape)
        weight=(w@a[...,None]).ravel()
        h=h0-(v.T*weight)@v
        e,q=np.linalg.eigh(h)
        # Entropic smoothing only in the minimizer. Tests always use eigvalsh.
        mu=1.e-5
        r=np.hypot(e,mu)
        val=g0+np.sum(r-e)+.5*off@off
        vs=((v@q)**2)@(1-e/r)
        gg=a+(w.swapaxes(1,2)@vs.reshape(*w.shape[:2],1))[:,:,0]
        return val,gg.ravel()
    res=minimize(fg,o.ravel(),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=limit,ftol=1.e-14,maxcor=14,gtol=1.e-9))
    return res.x.reshape(o.shape)

def tune(src,budget=.018478):
    t,h,g=reference()
    v,w,o,tree=sample(src)
    z=np.load(src)['angle_words'][N:]
    # Exact quadratic in the squared scale s for the two-body residual.
    x=factors(v,w)
    a=x.T@x
    peak=np.sum(t*a)/np.sum(a*a)
    center=np.linalg.norm(t-peak*a)
    if center>budget:
        print(src,'best scalar error',center,flush=True)
        return dict(filename=src,minimum_error=float(center))
    radius=np.sqrt((budget**2-center**2)/np.sum(a*a))
    scale=min(1.,np.sqrt(peak+radius))
    w*=scale
    orig=metric(h,g,v,w,o)[0]
    target=3.91517
    opt=optimize(h,g,v,w,o)
    def choice(s):
        return metric(h,g,v,w,o+s*(opt-o))[0]['E_gap']-target
    if choice(1)<0 and choice(0)>0:
        q=brentq(choice,0,1,xtol=1.e-12)
    elif choice(0)<0:
        q=brentq(choice,-50,0,xtol=1.e-12)
    else:q=1.
    off=o+q*(opt-o)
    met,h1,d,basis=metric(h,g,v,w,off)
    one,em=one_descent(h1,d,basis,tree,10,5)
    err=gram_error(t,v,w)
    met.update(em,**price(w.shape,met['lambda_eff']),error_2=float(err),origin=src,original=orig,
               offset_fraction=q,relative_scale=float(scale),shape=list(w.shape),bits=10,codebook_size=len(np.unique(z,axis=0)))
    tag='tuned_'+Path(src).name
    met['filename']=tag
    if met["E_gap"]>3.914898 and met["Lambda"]>49 and met["error_1"]<.02 and met["error_2"]<.0185:
        with np.load(OFF/'verifiers/dfthcsos/FeMoCo76o113e.fixed_shifts.npz') as data:
            np.savez(tag,U=v,W=w,H2_I=off+w.sum(1),tree_edges=tree,bits=10,angle_words=np.vstack([one,z]),
                     H1_I=data['H1_I'],Hsym_lower=data['Hsym_lower'])
    print(met,flush=True)
    return met

if __name__=='__main__':
    import sys
    results=[]
    for src in sys.argv[1:]:
        results.append(tune(src))
        Path('tuning.json').write_text(json.dumps(results,indent=2)+'\n')
