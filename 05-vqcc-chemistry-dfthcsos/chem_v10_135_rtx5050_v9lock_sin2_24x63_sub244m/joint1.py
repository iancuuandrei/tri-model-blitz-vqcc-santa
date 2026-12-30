# SPDX-License-Identifier: Apache-2.0
"""Exact continuous one-body prefix and offset optimization with fixed two-body W."""
from chemistry import *
from gauge import rephase
import coupled as co
from scipy.optimize import minimize
def joint(raw,x,e,w,o,stop,mu=0.0002,steps=250):
    n=len(o.ravel())
    v=x[:N].copy()
    u=co.decode(x[N:],e).reshape(*w.shape[:2],N)
    y=tensor(u,w)
    z0=o.ravel().copy()
    # Whiten the packed identity-offset coordinates.
    L=np.linalg.cholesky(y@y.T+mu*np.eye(n))
    Linv=np.linalg.inv(L)
    Y=Linv@y
    H0=raw.base-full(z0@y)
    r0,ev,V,val,perm=co.matched(H0,co.decode(v,e))
    _,amp=co.chart_gradient(v,e,np.zeros((N,N)))
    scale=1/np.maximum(np.abs(amp[:,:stop]*val[:,None]),.0005)
    def fg(z,output=False):
        a=v.copy()
        a[:,:stop]+=z[n:].reshape(N,stop)*scale/co.STEP
        rows=co.decode(a,e)
        off=z[:n]@Linv
        H=H0-full(z[:n]@Y)
        err,ev,V,vals,ass=co.matched(H,rows)
        cost=np.vdot(err,err)
        if output:
            coeff=(z0+off).reshape(o.shape)
            m,H=co.summary(raw,y,w,coeff,rows)
            return rephase(a,e,stop)[0],coeff,m
        adj=np.empty(N)
        adj[ass]=np.sum((rows@err)*rows,1)
        g1=Y@pack(err-(V*adj)@V.T)+mu*(Linv@off)
        ga,_=co.chart_gradient(a,e,2*vals[:,None]*(rows@err))
        return .5*(cost+mu*(off@off)),np.r_[g1,(ga[:,:stop]*scale).ravel()]
    res=minimize(fg,np.zeros(n+N*stop),jac=True,method='L-BFGS-B',options=dict(maxiter=steps,ftol=1.e-15,gtol=1.e-10,maxcor=14))
    a,off,meas=fg(res.x,True)
    return a,off,dict(meas,nit=int(res.nit),mu=mu)
if __name__=='__main__':
    raw=Chemistry()
    for key in sys.argv[1:]:
        with np.load(f'waves/{key}.npz') as z:
            x,e,w,o,stop=z['x'],z['edges'],z['W'],z['H2_I'],5*min(z['locked'])
        for mu in [.002,.0002,.00002]:
            a,off,m=joint(raw,x,e,w,o,stop,mu,300)
            print(key,m,peak(),flush=True)

