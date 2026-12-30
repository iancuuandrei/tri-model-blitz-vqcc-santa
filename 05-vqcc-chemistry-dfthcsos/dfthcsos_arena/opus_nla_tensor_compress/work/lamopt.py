# SPDX-License-Identifier: Apache-2.0
"""lambda_eff minimisation at fixed (R,B,C) under error_2 <= t: smoothing homotopy (graduated non-convexity) in the
L1 / nuclear terms, scaled L-BFGS on spheres x weights, interleaved exact Jacobi copy mixing."""
import argparse
from joint import *
from jacobi import jacobi_mix

def fit_C(U,w,W,C):
    """change the number of copies: truncate in the V-metric (keeps leading modes) or zero-pad"""
    R,B,C0=w.shape
    if C0==C: return U,w,W
    if C0<C:
        z=torch.zeros(R,B,C-C0,dtype=w.dtype,device=w.device); return U,torch.cat([w,z],2),torch.cat([W,z[:,0]],1)
    U,w,W=U.double(),w.double(),W.double(); S=torch.bmm(U,U.transpose(1,2))**2; K=torch.bmm(w.transpose(1,2),torch.bmm(S,w)); ev,q=torch.linalg.eigh(K); q=q[:,:,-C:]
    return U,torch.bmm(w,q),torch.bmm(q.transpose(1,2),W.unsqueeze(2)).squeeze(2)

def anneal(e,U,w,W,eps0=1e-2,eps1=2e-5,fac=0.8,inner=300,m=30,tmax=300,jac_every=6,jac_sweeps=2,y=2.0,rho=30.0,t=T_ERR,log=1,tag="",tail=1000,best=None,floor=EG_FLOOR,noise=0.0):
    R,B,C=w.shape; j=Joint(e,R,B,C,t=t,y=y,rho=rho,eps_w=eps0,eg_floor=floor); t0=time.time(); k=0; nt=0
    if noise>0: w=w+noise*w.abs().mean()*torch.randn_like(w)
    hist=[]
    while True:
        j.eps_w=max(eps1,eps0*fac**k); j.eps_h=max(1e-4,min(1e-2,30*j.eps_w))
        U,w,W,b=j.run(U,w,W,inner=inner,outer=1,m=m,tmax=max(2.0,tmax-(time.time()-t0)),log=False)
        k+=1; did=""
        if jac_every and k%jac_every==0:
            w2,W2,h=jacobi_mix(w,W,sweeps=jac_sweeps); w,W=w2.to(w.dtype),W2.to(W.dtype); did="J"
        mt=e.metrics(U,w,W); ok=mt["err"]<=0.017 and mt["egap"]>3.92
        if ok and (best is None or mt["leff"]<best[0]): best=(mt["leff"],U.clone(),w.clone(),W.clone(),mt)
        hist.append(mt["leff"])
        if log and k%log==0: print(f"  {tag}{k:3d}{did:1s} eps={j.eps_w:.1e} err={mt['err']:.6f} leff={mt['leff']:.4f} L2={mt['lam2']:.2f} L1={mt['lam1']:.2f} Eg={mt['egap']:.4f} y={j.y:.2f} yE={j.yE:.1f} best={best[0] if best else float('nan'):.4f} t={time.time()-t0:.0f}s",flush=True)
        if j.eps_w<=eps1:
            nt+=1
            if nt>=tail: break
        if time.time()-t0>tmax: break
    return U,w,W,best

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--C",type=int,default=0); ap.add_argument("--out"); ap.add_argument("--tmax",type=float,default=200)
    ap.add_argument("--eps0",type=float,default=1e-2); ap.add_argument("--eps1",type=float,default=2e-5); ap.add_argument("--fac",type=float,default=0.8); ap.add_argument("--inner",type=int,default=300); ap.add_argument("--m",type=int,default=30)
    ap.add_argument("--jac",type=int,default=6); ap.add_argument("--log",type=int,default=4); ap.add_argument("--y",type=float,default=2.0); ap.add_argument("--rho",type=float,default=30.0); ap.add_argument("--noise",type=float,default=0.0)
    a=ap.parse_args(); e=Engine(); U,w,W=load(a.src,"cuda",F64)
    if a.C: U,w,W=fit_C(U,w,W,a.C)
    m=e.metrics(U,w,W); print(a.src,tuple(w.shape),"start",{k:round(v,5) for k,v in m.items()},flush=True)
    U,w,W,best=anneal(e,U,w,W,eps0=a.eps0,eps1=a.eps1,fac=a.fac,inner=a.inner,m=a.m,tmax=a.tmax,jac_every=a.jac,log=a.log,y=a.y,rho=a.rho,noise=a.noise)
    if best: print("BEST",a.out,tuple(w.shape),{k:round(v,6) for k,v in best[4].items()},flush=True); save(WS/"work"/f"{a.out}.npz",*best[1:4])
    save(WS/"work"/f"{a.out}_last.npz",U,w,W)
