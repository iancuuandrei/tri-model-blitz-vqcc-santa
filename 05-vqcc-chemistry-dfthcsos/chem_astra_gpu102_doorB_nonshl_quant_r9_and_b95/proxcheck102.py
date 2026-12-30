# SPDX-License-Identifier: Apache-2.0
"""Independent FP64 ADMM cross-check using direct CPU residuals and no CUDA or gradient sharing."""
from receipt92 import *
from physics import STEP,angles,splitmass,chart_gradient,tax,proj
import gc
from scipy.optimize import minimize
def run():
    checkenv()
    p=HERE/'runs/D_cpu'
    p.mkdir()
    raw=Raw();raw.dual()
    del raw.M
    seeds=HERE/'inputs/r9'
    z=states.read(seeds)
    assert digest(seeds/'state.json')=='d85ed372825071a1aa604709436d24c124e611a0f348fd6469f55c0a89b4a270'
    edges=HERE/'inputs/refined.npy'
    assert digest(edges)=='f9757d2790b5e1605a65da258dbb469920038070710687f8f991d45e11e043a4'
    e=np.load(edges)
    u,w=z['u'],z['w']
    r,b,c=w.shape
    th=angles(u,e)
    q=np.rint(th/STEP)
    dual=np.zeros_like(th)
    rho=np.zeros_like(th)
    k=th.size
    logs=[]
    start=time.monotonic()
    sub=splitmass(e)
    for it,f in enumerate(np.r_[np.geomspace(.00023,.15,13),.28,.57,.99,1.,1.]):
        u=dm.reconstruct_u_vectors(th/np.pi,e).reshape(r,b,76)
        K=(u@u.transpose(0,2,1))**2
        G=w.transpose(0,2,1)@K@w
        mass=np.einsum('ijk,ijk->ij',w@G,w).reshape(-1,1)
        h=mass*(u.reshape(-1,76)**2@sub.T)
        score=h*(1.025-2*np.abs(th/STEP-np.rint(th/STEP)))**.66
        n=max(1,int(f*k))
        cut=np.partition(score.ravel(),-n)[-n]
        rel=score/max(1e-18,cut)
        weight=.000002+1.4/(1+(1./np.maximum(1e-7,rel))**10)
        if f==1:weight.fill(3.*2.**(it-16))
        rho=np.maximum(rho,2*np.maximum(h,1e-12)*weight)
        shift=dual/rho
        center=q*STEP-shift
        scale=1./np.sqrt(2*h+rho+1e-9)
        vx,l=np.linalg.eigh(K)
        vy,t=np.linalg.eigh(G)
        gain=1./np.sqrt(.001+vx[:,:,None]*vy[:,None,:])
        def unpack_step(dx):
            return th+dx[:k].reshape(th.shape)*scale,w+l@(dx[k:].reshape(w.shape)*gain)@t.transpose(0,2,1)
        def fg(dx):
            a,x=unpack_step(dx)
            u=dm.reconstruct_u_vectors(a/np.pi,e)
            P=proj(u).reshape(r,b,-1)
            y=(x.transpose(0,2,1)@P).reshape(r*c,-1)
            E=y.T@y
            E-=raw.target
            err=np.vdot(E,E)
            gy=(y@E).reshape(r,c,-1)
            del E,y
            gw=P@gy.transpose(0,2,1)
            del P
            gu=np.empty_like(u)
            for ii in range(r):
                ind=slice(ii*b,(ii+1)*b)
                gu[ind]=2*np.einsum('ijk,ik->ij',unpack(x[ii]@gy[ii]),u[ind])
            g=chart_gradient(a/STEP,e,gu)[0]
            val,dw=tax(x)
            val=.25*err+1.e-5*val+.5*np.sum(rho*(a-center)**2)
            grad=(g+rho*(a-center))*scale
            dg=(l.transpose(0,2,1)@(gw+1.e-5*dw)@t)*gain
            return val*1.e6,np.concatenate([grad.ravel(),dg.ravel()])*1.e6
        dx=np.zeros(k+w.size)
        if it==0:
            rng=np.random.default_rng(2026)
            v=rng.normal(size=len(dx))
            v/=np.linalg.norm(v)
            analytic=fg(dx)[1]@v
            eps=1.e-8
            numeric=(fg(eps*v)[0]-fg(-eps*v)[0])/(2*eps)
            relerr=abs(analytic-numeric)/max(abs(analytic),1e-10)
            print('gradient',analytic,numeric,relerr,flush=True)
            assert relerr<.0005
        fit=minimize(fg,dx,jac=True,method='L-BFGS-B',options=dict(maxiter=14,maxcor=10,ftol=1.e-14,gtol=1.e-10))
        th,w=unpack_step(fit.x)
        new=np.rint((th+shift)/STEP)
        primal=th-new*STEP
        dual+=.55*rho*primal
        rec=dict(iteration=it,f=f,primal_rms_ticks=np.sqrt(np.mean((primal/STEP)**2)),dual_norm=np.linalg.norm(dual),changed=int((new!=q).sum()),calls=fit.nfev,steps=fit.nit,merit=fit.fun,seconds=time.monotonic()-start,process=cpu_info())
        q=new
        logs.append(rec)
        print(it,fit.nit,fit.nfev,fit.fun,rec['changed'],rec['seconds'],peak_rss(),flush=True)
        del fit,dx
        gc.collect()
    np.savez(p/'snap.npz',q=(q.astype(int)%128).astype('u1'),e=e,w=w)
    savejson(p/'report.json',dict(method='D_cpu',gradient_relative=relerr,ledger=logs,input_sha256=digest(seeds/'state.json'),sha256=digest(p/'snap.npz')))
if __name__=='__main__':run()
