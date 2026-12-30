# SPDX-License-Identifier: Apache-2.0
"""FeMoCo FP64 offset and copy-gauge minimization. No change to directions or W W^T.
Angle tables store H2_I = o + sum_b W. Continuous #105 files store o itself.
"""
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,linear_sum_assignment
import argparse,json
ROOT=Path(__file__).resolve().parent
I,J=np.tril_indices(76)
SCALE=np.where(I==J,1.,np.sqrt(2.))
FLOOR=3.914898
def pack(h): return h[...,I,J]*SCALE
def full(z):
    h=np.empty((*z.shape[:-1],76,76))
    h[...,I,J]=h[...,J,I]=z/SCALE
    return h
def context():
    with np.load(ROOT/'context.npz') as z:return z['base'],float(z['g0'])
def factors(u,w):
    out=np.empty((len(w),w.shape[2],len(I)))
    for i,(a,b) in enumerate(zip(u,w,strict=True)):
        out[i]=b.T@((a[:,I]*a[:,J])*SCALE)
    return out.reshape(-1,len(I))
def decode(q,e,bits=7):
    from onebody_residue import decode as dec
    return dec(q.astype(int),e,bits)
def read(path):
    with np.load(path,allow_pickle=False) as z:data=dict(z)
    w=data['W'].astype(float)
    if 'angle_words' in data:
        words=data['angle_words']
        allu=decode(words,data['tree_edges'],int(data.get('brot',7)))
        u=allu[76:].reshape(*w.shape[:2],76)
        one=allu[:76]
        o=data['H2_I'].astype(float)-w.sum(1)
    else:
        u=data['U'].astype(float)
        one=None
        o=data['H2_I'].astype(float)
    u=u/np.linalg.norm(u,axis=2,keepdims=True)
    return data,u,w,o,one
def hprime(y,o,base):return base-full(o.ravel()@y)
def metrics(H,w,o,g0,one=None):
    v,V=np.linalg.eigh(H)
    gap=g0-2*v[v<0].sum()+.5*o.ravel()@o.ravel()
    lam=abs(v).sum()+.25*np.sum((abs(w).sum(1)+abs(o+w.sum(1)))**2)
    eff=np.sqrt(gap*(2*lam-gap)) if 0<gap<=2*lam else np.inf
    info=dict(E_gap=float(gap),Lambda=float(lam),lambda_eff=float(eff))
    if one is not None:
        a=one/np.linalg.norm(one,axis=1,keepdims=True)
        idx=linear_sum_assignment(-abs(a@V))[1]
        info['e1_mHa']=float(1000*np.linalg.norm((a.T*v[idx])@a-H))
    return info
def rotate(w,o,n=150):
    """Minimize the column 1-norm penalty on products of orthogonal groups.
    Cayley charts are recentered as smoothing decreases. Retain the best
    exact nonsmoothed value per block, even if the smooth endpoint is worse.
    """
    x=np.concatenate((w,(o+w.sum(1))[:,None]),axis=1)
    c=w.shape[-1]
    eye=np.eye(c)
    def energy(x):return np.sum(abs(x).sum(1)**2,axis=1)
    for eps in (3.e-5,1.e-6,4.e-8,1.e-9):
        best=x.copy()
        value=energy(x)
        def fun(z):
            a=z.reshape(len(x),c,c)
            inv=np.linalg.inv(eye+a-a.swapaxes(1,2))
            p=x@inv
            b=2*p-x
            val=energy(b)
            ok=val<value
            best[ok]=b[ok];value[ok]=val[ok]
            t=np.sqrt(b*b+eps**2)
            norm=t.sum(1)
            g=-4*p.swapaxes(1,2)@(norm[:,None]*b/t)@inv.swapaxes(1,2)
            return np.sum(norm**2),(g-g.swapaxes(1,2)).ravel()
        minimize(fun,np.zeros(len(x)*c*c),method='L-BFGS-B',jac=True,
                 options=dict(maxiter=n,ftol=1.e-15,gtol=1.e-10,maxcor=10))
        x=best
    return x[:,:-1],x[:,-1]-x[:,:-1].sum(1)
def offsets(w,o,y,base,g0,one=None,box=.035,n=250,one_limit=19.5):
    """Box on coordinate changes in the current copy gauge, with spectral
    smoothing for the search only. Guard the true gap and rematched e1."""
    mass=w.sum(1); ell=abs(w).sum(1)
    h0=hprime(y,o,base)
    best=metrics(h0,w,o,g0,one)
    limit=max(one_limit,best.get('e1_mHa',0.))
    best_o=o.copy()
    def consider(v):
        nonlocal best,best_o
        a=metrics(hprime(y,v,base),w,v,g0,one)
        if a['E_gap']>FLOOR+1.e-6 and a.get('e1_mHa',0.)<=limit and a['lambda_eff']<best['lambda_eff']:
            best=a;best_o=v.copy()
    bounds=np.column_stack((o.ravel()-box,o.ravel()+box))
    for eps in (1.e-5,3.e-7,1.e-9):
        def fg(z):
            a=z.reshape(o.shape)
            v,V=np.linalg.eigh(hprime(y,a,base))
            t=np.sqrt(v*v+eps*eps)
            b=a+mass
            ib=np.sqrt(b*b+eps*eps)
            gap=g0+(t-v).sum()+.5*(z@z)
            L=t.sum()+.25*np.sum((ell+ib)**2)
            dgap=(L-gap)/4
            dL=gap/4
            viol=min(0.,gap-FLOOR-2.e-6)
            dgap+=2.e7*viol
            dH=(dL+dgap)*v/t-dgap
            grad=dgap*z+.5*dL*((ell+ib)*b/ib).ravel()-y@pack((V*dH)@V.T)
            return gap*(L-.5*gap)/4+1.e7*viol**2,grad
        res=minimize(fg,best_o.ravel(),jac=True,method='L-BFGS-B',bounds=bounds,
                     options=dict(maxiter=n,maxcor=20,ftol=1.e-15,gtol=1.e-9))
        x=best_o.copy()
        for scale in (1.,.75,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625):
            consider(x+scale*(res.x.reshape(o.shape)-x))
    return best_o
def polish(u,w,o,one=None,n=150,box=.035,one_limit=19.5):
    base,g0=context()
    w0=np.array(w,float)
    w=w0.copy();o=np.array(o,float)
    report={}
    for i in range(2):
        w,o=rotate(w,o,n)
        y=factors(u,w)
        report[f'rotation_{i}']=metrics(hprime(y,o,base),w,o,g0,one)
        o=offsets(w,o,y,base,g0,one,box,n*2,one_limit)
        report[f'offset_{i}']=metrics(hprime(y,o,base),w,o,g0,one)
        del y
    report['max_gram_delta']=float(np.max(abs(w@w.swapaxes(1,2)-w0@w0.swapaxes(1,2))))
    assert report['max_gram_delta']<1e-10
    return w,o,report
def tangent_table(u,w,o,one,steps=40,box=.035,one_limit=19.5):
    """Descend along the active gap surface while retaining submitted rows.
    Reproject on the nonlinear gap and check rematched error at each trial.
    The box is local to the start of this optional final phase."""
    base,g0=context()
    y=factors(u,w)
    z=o.copy()
    initial=metrics(hprime(y,o,base),w,o,g0,one)
    limit=max(initial['e1_mHa'],one_limit)
    best=initial
    effort=.025
    target=FLOOR+4.e-6
    for _ in range(steps):
        H=hprime(y,z,base)
        val,V=np.linalg.eigh(H)
        ev=val[linear_sum_assignment(-abs(one@V))[1]]
        A=one[linear_sum_assignment(-abs(V.T@one.T))[1]]
        E=(one.T*ev)@one-H
        gerr=y@pack(E-(V*((A@E)*A).sum(1))@V.T)
        g=z.ravel()+2*y@pack(V[:,val<0]@V[:,val<0].T)
        b=z+w.sum(1)
        grad=(.5*(b+np.sign(b)*abs(w).sum(1))).ravel()-y@pack((V*np.sign(val))@V.T)
        if g@g<1.e-14:break
        ortho=lambda a:a-g*((a@g)/(g@g))
        step=-ortho(grad)
        gn=ortho(gerr)
        if best['e1_mHa']>limit-.05 and gn@gn>1e-18:
            step-=max(0.,step@gn/(gn@gn)+.12*np.linalg.norm(step)/np.linalg.norm(gn))*gn
        step/=max(1.e-14,np.linalg.norm(step))
        delta=full(step@y);normal=full(g@y)
        accepted=False
        for frac in [1.,.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625]:
            scale=frac*effort
            t=0.
            for j in range(8):
                cand=z+(scale*step+t*g).reshape(z.shape)
                trial=H-scale*delta-t*normal
                v,U=np.linalg.eigh(trial)
                gap=g0-2*v[v<0].sum()+.5*np.square(cand).sum()
                if abs(gap-target)<2e-8:break
                neg=U[:,v<0]
                slope=g@cand.ravel()+2*np.sum((normal@neg)*neg)
                if slope<1.e-9:break
                t-=(gap-target)/slope
            if gap<=FLOOR+1.e-6 or np.max(abs(cand-o))>box:continue
            val_new=metrics(trial,w,cand,g0,one)
            if val_new['e1_mHa']<=limit+1.e-10 and val_new['lambda_eff']<best['lambda_eff']:
                z=cand
                best=val_new
                effort=min(.04,1.65*scale)
                accepted=True
                break
        if not accepted:break
    return z,best

def run(path,out,n=150,box=.035,one_limit=19.5,steps=0):
    data,u,w,o,one=read(path)
    base,g0=context()
    before=metrics(hprime(factors(u,w),o,base),w,o,g0,one)
    w,o,rep=polish(u,w,o,one,n,box,one_limit)
    if steps and one is not None:
        o,rep['tangent']=tangent_table(u,w,o,one,steps,box,one_limit)
    data['W']=w
    data['H2_I']=o+w.sum(1) if one is not None else o
    out=Path(out)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.resolve()==Path(path).resolve():raise ValueError('input is immutable')
    np.savez(out,**data)
    info=dict(before=before,**rep)
    out.with_suffix('.json').write_text(json.dumps(info,indent=2))
    print(path,before,rep.get('tangent',rep['offset_1']),flush=True)
    return info
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--out',type=Path,default=Path('polished'))
    p.add_argument('--iters',type=int,default=150)
    p.add_argument('--box',type=float,default=.035)
    p.add_argument('--one-limit',type=float,default=19.5)
    p.add_argument('--tangent',type=int,default=0,help='extra active-gap steps for seven-bit tables')
    a=p.parse_args()
    for path in a.paths:run(path,a.out/path.name,a.iters,a.box,a.one_limit,a.tangent)
