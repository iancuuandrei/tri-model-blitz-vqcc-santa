# SPDX-License-Identifier: Apache-2.0
"""Exact copy rotation followed by convex identity-offset optimization."""
import json,sys
from pathlib import Path
import numpy as np
from scipy.optimize import minimize,brentq,linear_sum_assignment
from bounds import CACHE,P,Q,S,unpack
from compact import unit,proj,blocks
from tenfit import original
import mixing

def one(h,x,o):
    h1=h-unpack(o.ravel()@x)
    ev,q=np.linalg.eigh(h1)
    return h1,ev,q.T
def convex(h,x,w,initial,alpha=.0135,steps=80):
    # This scalarization of (gap,Lambda) is convex; smoothing is confined
    # to the gradient search. Evaluate the original nonsmooth gates separately.
    s=w.sum(1).ravel()
    norm=abs(w).sum(1).ravel()
    def fg(t):
        h1,e,q=one(h,x,t)
        d=np.hypot(e,2.e-6)
        a=np.hypot(t+s,1.e-6)
        sign=(q.T*(e/d))@q
        sub=-(x@(sign[P,Q]*S))
        f=(1+alpha)*d.sum()-np.trace(h1)+.5*t@t+.25*alpha*np.sum((norm+a)**2)
        grad=(1+alpha)*sub+t+s+.5*alpha*(norm+a)*(t+s)/a
        return float(f),grad
    opt=minimize(fg,initial.ravel(),jac=True,method='L-BFGS-B',
        options=dict(maxiter=steps,ftol=1.e-14,maxcor=14,gtol=1.e-9))
    return opt.x.reshape(initial.shape),dict(steps=int(opt.nit),loss=float(opt.fun),converged=bool(opt.success),alpha=alpha)
def direct(h,x,w,o,g0,scale):
    h1,e,q=one(h,x,o*scale)
    g=float(g0+abs(e).sum()-e.sum()+.5*np.sum(o**2))
    lam=float(abs(e).sum()+.25*np.sum((abs(w).sum(1)*scale+abs(w.sum(1)*scale+o))**2))
    return dict(E_gap=g,Lambda=lam,lambda_eff=float(np.sqrt(g*(2*lam-g))) if g>0 and g<2*lam else None)
def gauge(v,edges,bits):
    v=v.reshape(-1,76).copy()
    top=1<<(bits-1)
    out=np.empty((len(v),75),np.int32)
    for k in reversed(range(75)):
        i,j=edges[k]
        a=np.arctan2(v[:,j],v[:,i])*top/np.pi
        z=np.rint(a).astype(np.int32)
        out[:,k]=z%top
        v[:,i]=np.hypot(v[:,i],v[:,j])*np.where((z&top)!=0,-1.,1.)
    return out
def decode(z,edges,bits,live=False):
    a=np.zeros((len(z),76));a[:,0]=1.
    care=np.empty(z.shape,bool)
    amp=np.empty(z.shape)
    ang=z*(np.pi/(1<<(bits-1)))
    s,c=np.sin(ang),np.cos(ang)
    if live:
        s[z%(1<<(bits-1))==0]=0
        c[z%(1<<(bits-1))==1<<(bits-2)]=0
    for k,(i,j) in enumerate(edges):
        care[:,k]=a[:,i]!=0
        amp[:,k]=abs(a[:,i])
        a[:,j]=a[:,i]*s[:,k]
        a[:,i]*=c[:,k]
    return a,care,amp
def one_error(z,edges,bits,h1,e,q):
    u=unit(decode(z,edges,bits)[0])
    i,j=linear_sum_assignment(-abs(u@q.T))
    return float(np.linalg.norm((u[i].T*e[j])@u[i]-h1))
def archive(path,w,o,u,z,edges,log,ref):
    np.savez(path+'.npz',U=u,W=w,H2_I=o+w.sum(1),tree_edges=edges,
        H1_I=ref['H1_I'],Hsym_lower=ref['Hsym_lower'],angle_words=z)
    Path(path+'.json').write_text(json.dumps(log,indent=2))
def solve(tag,save,rounds=9):
    with np.load(CACHE/'femoco_ref_cache.npz') as data:
        ref=dict(data)
    z,e,u,w0,o0=original()
    z=gauge(u,e,10)
    if tag.startswith('grid'):
        z=np.load('fits/'+tag+'_angles.npz')['z']
        u=unit(decode(z,e,10)[0]).reshape(65,60,76)
    uq=unit(decode(z,e,10)[0]).reshape(u.shape)
    assert np.min(np.abs(np.sum(uq*u,axis=2)))>1-1.e-13
    u=uq
    with np.load('fits/'+tag+'.npz') as data:w=data['W']
    # Best initial contraction in the new orbital span. A small ridge
    # regularizes ill-conditioned, low-energy directions.
    v=proj(u)
    g=v@v.transpose(0,2,1)
    rhs=(w.transpose(0,2,1)@g@w0@o0[:,:,None])
    o=np.linalg.solve(w.transpose(0,2,1)@g@w+np.eye(w.shape[2])*2.e-5,rhs)[:,:,0]
    h=ref['h1_thc']-56.5*ref['S']+ref['beta_1']*np.eye(76)
    g0=float(-22140.27335-ref['ecore']+113*ref['beta_1'])
    x=blocks(v,w)
    o,record=convex(h,x,w,o,alpha=.003,steps=65)
    print(tag,'before',direct(h,x,w,o,g0,1.),flush=True)
    w,wb,loss=mixing.optimize(w,o+w.sum(1),rounds)
    o=wb-w.sum(1)
    x=blocks(v,w)
    o,record2=convex(h,x,w,o,alpha=.0135,steps=115)
    gram=x.T@x
    diff=gram-ref['H2_mat']
    rr=np.sum(diff*diff);rg=np.sum(diff*gram);gg=np.sum(gram*gram)
    def err(t):
        d=t*t-1.
        return float(np.sqrt(rr+d*(2*rg+d*gg)))
    def evalscale(t):return direct(h,x,w,o,g0,t)
    tgt=3.91525
    scale=brentq(lambda t:evalscale(t)['E_gap']-tgt,.995,1.005,xtol=1.e-13)
    if err(scale)>.019975 and err(1)<.019975 and scale>1:
        scale=brentq(lambda t:err(t)-.019975,1,scale)
    physical=evalscale(scale)
    physical.update(error_2=err(scale),scale=scale,error_before_scale=err(1.))
    h1,ev,q=one(h,x,o*scale)
    a=gauge(q,e,10)
    physical['error_1']=one_error(a,e,10,h1,ev,q)
    z=np.vstack((a,z))
    valid=physical['error_1']<=.02 and physical['error_2']<=.02 and physical['Lambda']>49 and 3.914898<physical['E_gap']<2*physical['Lambda']
    print(tag,physical,'valid',valid,flush=True)
    log=dict(source=tag,metrics=physical,packed_pass=valid,jacobi=loss,convex=[record,record2])
    archive(save,w*scale,o,u,z,e,log,ref)
if __name__=='__main__':
    for tag in sys.argv[1:]:
        solve(tag,'fits/'+tag+'_grid')
