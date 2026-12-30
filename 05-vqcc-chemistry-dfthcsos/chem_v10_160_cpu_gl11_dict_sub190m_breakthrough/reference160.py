# SPDX-License-Identifier: Apache-2.0
"""Symmetric THC reference with unrestricted K by K core. Exact variable projection."""
from continuous import *
def refit(K,steps):
    ix,_,_=design(K,12,111)
    d=seed(K,ix)
    hist=[];start=time.monotonic()
    def model(u):
        z=proj(u);G=(u@u.T)**2
        B=z@M
        T=B@z.T
        inv=np.linalg.inv(G)
        P=inv@T@inv;P=(P+P.T)/2
        return z,G,B,P,T
    z,G,B,P,T=model(d)
    scale0=np.sqrt((P*(P@G)).sum(1).clip(1e-8))[:,None]
    del z,G,B,P,T
    def fg(t):
        v=d+t.reshape(d.shape)/scale0
        u=normalized(v);z,G,B,P,T=model(u)
        val=m2-np.vdot(P,T)
        grad=pull(P@((G@P)@z-B),u)/np.linalg.norm(v,axis=1)[:,None]
        hist.append(float(1e3*np.sqrt(max(0,val))))
        if len(hist)%20==1:print(K,len(hist),hist[-1],time.monotonic()-start,cap(),flush=True)
        return .25*val,(grad/scale0).ravel()
    res=minimize(fg,np.zeros(d.size),method='L-BFGS-B',jac=True,options=dict(maxiter=steps,ftol=1e-14,maxcor=7,gtol=1e-10))
    u=normalized(d+res.x.reshape(d.shape)/scale0);z,G,B,P,T=model(u)
    y=P@z
    er=1e3*np.sqrt(sum(np.sum((z[:,i:i+100].T@y-M[i:i+100])**2) for i in range(0,len(M),100)))
    L=np.linalg.cholesky(G)
    vals=np.linalg.eigvalsh(L.T@P@L)
    info=dict(K=K,e_c=er,psd_same_D_mHa=np.hypot(er,1e3*np.linalg.norm(np.minimum(vals,0))),history=hist,iterations=res.nit,seconds=time.monotonic()-start,peak=cap())
    print(K,er,info['psd_same_D_mHa'],cap(),flush=True)
    np.savez(f'chem/ref_{K}.npz',D=u,P=P)
    g.safe_dump_json(f'chem/ref_{K}.json',info)
if __name__=='__main__':
    for k in [256,512]:refit(k,260)

