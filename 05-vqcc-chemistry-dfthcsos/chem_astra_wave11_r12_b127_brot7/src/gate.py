# SPDX-License-Identifier: Apache-2.0
# Modified for the cold ADMM study. See NOTICE.wave10.
"""Tune all identity offsets and column scales jointly, with exact gap elimination."""
from onebody import *
from rank import canonical,ranks
from scipy.optimize import minimize
from hashlib import sha256
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
def projected(a0,G,M,y,w,o,gap=3.914901):
    h=a0-unpack(o@y)
    ev=np.linalg.eigvalsh(h)
    budget=2*(gap-G-np.sum(abs(ev)-ev))
    assert budget>0
    K=(y@y.T)**2
    v=(y@M*y).sum(1)
    Q=float(np.vdot(M,M))
    s=w.sum(1).ravel()
    l1=np.abs(w).sum(1).ravel()
    def values(x):
        # q rescales each w column by sqrt(q) and o by the reciprocal.
        # This leaves the entire absorbed matrix, including eigenvectors, invariant.
        z=np.exp(x)
        norm=(o**2/z).sum()/budget
        q=z*norm
        root=q**.5
        inside=o/root+s*root
        mag=l1*root+abs(inside)
        reg=.25*np.sum(mag**2)
        dreg=.25*mag/root*(l1+np.sign(inside)*(s-o/q))
        e2grad=K@q-v
        e2sq=Q+(e2grad-v)@q
        def pull(g):
            return q*g-(q@g)*(o**2/q)/budget
        return float(e2sq),float(reg),pull(2*e2grad),pull(dreg),q
    x=np.zeros(len(o))
    start=values(x)
    best=start
    tip=[]
    for mu in (0.,1.5e-6,1.8e-5,1.8e-4):
        def fg(x):
            loss,reg,dL,dR,_=values(x)
            return (loss+mu*reg)*1e5,(dL+mu*dR)*1e5
        res=minimize(fg,x,jac=True,method='L-BFGS-B',bounds=[(-.36,.36)]*len(o),options=dict(maxiter=120,maxcor=10,ftol=1.e-14))
        x=res.x
        now=values(x)
        tip.append([mu,int(res.nit),np.sqrt(now[0]),now[1]])
        if now[0]<.01992**2:
            if best[0]>=.01992**2 or now[1]<best[1]:best=now
        elif best[0]>.01992**2 and now[0]<best[0]:best=now
        if mu and now[0]>.01992**2:break
    print('offset fit',np.sqrt(start[0]),start[1],tip,flush=True)
    root=best[-1]**.5
    scale=root.reshape(len(w),-1)
    return w*scale[:,None,:],(o/root).reshape(scale.shape),tip


