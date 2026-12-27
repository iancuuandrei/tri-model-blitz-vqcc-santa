"""Nonlinear continuous fits of the most attractive small PREPARE shapes.

For speed, train against the leading modes in the measured eigencache.
All reported acceptance errors use the full double-precision pair matrix.
"""
import json,time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from mathframe import N,D,CACHE,reference,unpack,unit,project,gram_error
from frames import minimize_scalar

def initialize(e,v,r,b,c):
    ids=np.arange(r*c).reshape(c,r).T
    # Mix in a fixed orthogonal basis to avoid assigning the entire trace
    # direction to a single low-orbital-rank copy.
    raw=v[:,:r*c].T.astype(float)*np.sqrt(e[:r*c,None])
    q,_=np.linalg.qr(np.random.default_rng(411).standard_normal((r*c,r*c)))
    modes=q@raw
    d,z=np.linalg.eigh(unpack(modes))
    us=[];ws=[]
    for group in ids:
        top=np.argsort(-abs(d[group].ravel()))[:b]
        u=z[group].swapaxes(1,2).reshape(-1,N)[top]
        weights=np.linalg.solve((u@u.T)**2+1.e-6*np.eye(b),project(u)@modes[group].T)
        us.append(u);ws.append(weights)
    return np.array(us),np.array(ws)

def fit(t,e,v,r,b,c,steps,cut=176):
    u,w=initialize(e,v,r,b,c)
    initial,w=minimize_scalar(t,u,w)
    target=(v[:,:cut].astype(np.float32)*np.sqrt(e[:cut].astype(np.float32))).copy(order='C')
    norm2=np.sum(e[:cut]**2)
    dtype=np.float32
    hist=[];start=time.time()
    # Scale the leaf coefficients to match unit-sphere update magnitudes.
    size=u.size;amplitude=.13
    def parse(x):
        a=x[:size].reshape(r,b,N)
        norm=np.linalg.norm(a,axis=2,keepdims=True)
        return a/norm,norm,x[size:].reshape(r,b,c)*amplitude
    def fg(x):
        a,length,weights=parse(x.astype(dtype))
        p=project(a)
        y=(weights.swapaxes(1,2)@p).reshape(r*c,D)
        gram=y@y.T
        prod=y@target
        value=.25*(np.sum(gram*gram,dtype=float)+norm2-2*np.sum(prod*prod,dtype=float))
        gy=(gram@y-prod@target.T).reshape(r,c,D)
        gw=p@gy.swapaxes(1,2)
        gp=(weights@gy).reshape(-1,D)
        gu=np.empty((r*b,N),dtype=dtype)
        for k in range(0,r*b,128):
            sl=slice(k,k+128)
            gu[sl]=2*(unpack(gp[sl])@a.reshape(-1,N)[sl,:,None])[:,:,0]
        gu=gu.reshape(r,b,N)
        gu=(gu-a*np.sum(a*gu,axis=-1,keepdims=True))/length
        hist.append(float(np.sqrt(max(0,4*value))))
        if len(hist)%10==0:print((r,b,c),len(hist),hist[-1],time.time()-start,flush=True)
        return float(value),np.r_[gu.ravel(),amplitude*gw.ravel()].astype(float)
    x0=np.r_[u.ravel(),w.ravel()/amplitude]
    res=minimize(fg,x0,jac=True,method='L-BFGS-B',options=dict(maxiter=steps,maxcor=8,ftol=1.e-11,gtol=1.e-7))
    af,_,wf=parse(res.x)
    final=gram_error(t,af,wf)
    return dict(shape=[r,b,c],steps=int(res.nit),RBC=r*b*c,training_modes=cut,objective_history=hist,
                full_start=initial,full_error_2=final,termination=str(res.message))

def main():
    t,_,_=reference()
    with np.load(CACHE/'femoco_h2s_eigs.npz') as data:e,v=data['eigs'],data['vecs']
    results=[]
    for r,b,c,steps in [(58,11,5,60),(5,60,60,60),(80,12,4,50),(24,16,21,30)]:
        row=fit(t,e,v,r,b,c,steps)
        results.append(row)
        Path('small_fits.json').write_text(json.dumps(results,indent=2)+'\n')
        print('full',r,b,c,row['full_start'],row['full_error_2'],flush=True)

if __name__=='__main__':main()
