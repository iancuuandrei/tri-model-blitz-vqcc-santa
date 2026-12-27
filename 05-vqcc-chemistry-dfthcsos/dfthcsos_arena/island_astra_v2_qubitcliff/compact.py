# SPDX-License-Identifier: Apache-2.0
"""Spectral initialization, PSD block ALS and sphere-constrained L-BFGS."""
import numpy as np
from bounds import P,Q,S,D,N,load,unpack
from scipy.optimize import minimize
import time, json
from pathlib import Path

def unit(v):
    return v/np.linalg.norm(v,axis=-1,keepdims=True)
def proj(u):
    v=u.reshape(-1,N)
    return ((v.T[P]*v.T[Q])*S[:,None]).T.copy().reshape(*u.shape[:2],D)
def blocks(p,w):
    return (w.transpose(0,2,1)@p).reshape(-1,D)
def err(u,w,h):
    x=blocks(proj(unit(u)),w)
    return float(np.linalg.norm(x.T@x-h))

def init(e,r,b,c):
    # Choose the next group by the largest unexplained covariance in pair space.
    # Restrict its seed eigenmatrix to b orthonormal singular directions.
    z=e['vecs'][:,:384].astype(float)*np.sqrt(e['eigs'][:384])
    m=np.eye(z.shape[1])
    v=[]
    for i in range(r):
        a=z[::79].T@np.sin((i+1)*np.arange(0,D,79))
        for _ in range(12):
            a=m@(a*e['eigs'][:len(a)])
            a/=np.linalg.norm(a)
        mat=unpack(z@a)
        s,q=np.linalg.eigh(mat)
        u=q[:,np.argsort(-abs(s))[:b]].T
        v.append(u)
        y=proj(u[None])[0]@z
        f=y@m
        d=np.linalg.eigvalsh(f@y.T)[-1]
        m-=f.T@f/(d+1.e-10)
    return np.array(v)
def als(u,h,c,sweeps=2):
    # Exact minimization in a single PSD block under rank <= c.
    r,b,n=u.shape
    p=proj(u)
    g=p@p.transpose(0,2,1)
    lam,q=np.linalg.eigh(g)
    whitening=(q/np.sqrt(np.maximum(lam[:,None,:],1.e-10)))@q.transpose(0,2,1)
    a=whitening@p
    k=a.reshape(-1,D)
    target=(a@(k@h).reshape(a.shape).transpose(0,2,1))
    gram=(k@k.T).reshape(r,b,r,b).transpose(0,2,1,3)
    v=np.zeros((r,b,c))
    for sweep in range(sweeps):
        for i in range(r):
            det=gram[i]@v
            det[i]=0
            loc=target[i]-np.sum(det@det.transpose(0,2,1),axis=0)
            s,q=np.linalg.eigh(loc)
            v[i]=q[:,-c:]*np.sqrt(np.maximum(s[-c:],1.e-10))
    return whitening@v

def value_grad(u,w,zt,hh):
    p=proj(u)
    x=blocks(p,w)
    g=x@x.T
    z=x@zt
    loss=.25*(hh+np.sum(g*g)-2*np.sum(z*z))
    gx=(g@x-z@zt.T).reshape(len(u),w.shape[2],D)
    gw=p@gx.transpose(0,2,1)
    gu=2*(unpack(w@gx)@u[...,None])[...,0]
    gu-=u*(gu*u).sum(-1,keepdims=True)
    return loss,gu,gw
def solve(u,w,h,e,steps,cut=360):
    zt=np.ascontiguousarray(e['vecs'][:,:cut].astype(float)*np.sqrt(e['eigs'][:cut]))
    hh=np.sum(h*h)
    a=blocks(proj(u),w).reshape(len(u),w.shape[2],D)
    scale=np.sqrt(np.sum((w@a)**2,axis=-1,keepdims=True)+2.e-4)
    sw=np.sqrt(np.sum(a*a,axis=-1)[:,None,:]+.003)
    def fg(z):
        vec=z[:u.size].reshape(u.shape)/scale
        wt=z[u.size:].reshape(w.shape)/sw
        norms=np.linalg.norm(vec,axis=-1,keepdims=True)
        loss,gu,gw=value_grad(vec/norms,wt,zt,hh)
        return loss,np.r_[(gu/scale/norms).ravel(),(gw/sw).ravel()]
    res=minimize(fg,np.r_[(u*scale).ravel(),(w*sw).ravel()],method='L-BFGS-B',jac=True,
                 options=dict(maxiter=steps,ftol=1.e-15,gtol=1.e-9,maxcor=14))
    return unit(res.x[:u.size].reshape(u.shape)/scale),res.x[u.size:].reshape(w.shape)/sw,int(res.nit)
def train(r,b,c,h,e,rounds=3,steps=45):
    start=time.monotonic()
    key=f'{r}x{b}x{c}'
    print(key,'start',flush=True)
    u=init(e,r,b,c)
    w=als(u,h,min(b,c),3)
    if c>b:w=np.pad(w,((0,0),(0,0),(0,c-b)))
    hist=[dict(stage='ALS',error_2=err(u,w,h))]
    print(key,hist[-1],flush=True)
    for i in range(rounds):
        u,w,nit=solve(u,w,h,e,steps,320 if i<rounds-1 else 512)
        val=err(u,w,h)
        hist.append(dict(stage='LBFGS',iterations=nit,error_2=val))
        print(key,hist[-1],time.monotonic()-start,flush=True)
    np.savez(f'fits/{key}.npz',U=u,W=w)
    Path(f'fits/{key}.json').write_text(json.dumps(hist,indent=2))
    return hist
if __name__=='__main__':
    import sys
    f,e=load()
    Path('fits').mkdir(exist_ok=True)
    for s in sys.argv[1:]:
        train(*map(int,s.split('x')),f['H2_mat'],e)
