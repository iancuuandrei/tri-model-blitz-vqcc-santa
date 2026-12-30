# SPDX-License-Identifier: Apache-2.0
"""Driver: smoothing homotopy + FastJoint L-BFGS + exact Jacobi copy mixing. Tracks the best *feasible* true metrics."""
import argparse
from fast import *
from jacobi import jacobi_mix
from lamopt import fit_C

def is_ok(mt): return mt["err"]<=0.01699999 and mt["egap"]>3.92001 and mt["Lam"]>49.5

def anneal(e,U,w,W,eps0=1e-2,eps1=1e-5,fac=0.8,inner=400,m=50,tmax=300,jac_every=5,jac_sweeps=2,y=1.5,yE=10.0,rho=30.0,t=T_ERR,log=5,tag="",best=None,out=None,ntail=6,l1u=0.0,maskU=None,floor=EG_FLOOR,ftail=2e-5):
    R,B,C=w.shape; dt=e.dt; U,w,W=U.to(dt),w.to(dt),W.to(dt); j=FastJoint(e,R,B,C,t=t,y=y,rho=rho,m=m,floor=floor); j.yE=yE; j.l1u=l1u; j.maskU=maskU
    t0=time.time(); k=0; tail=[]; nit=0
    while True:
        j.eps_w=max(eps1,eps0*fac**k); j.eps_h=max(1e-4,min(1e-2,30*j.eps_w)); k+=1
        U,w,W,info=j.minimize(j.pk.pack(U,w,W),maxit=inner,tmax=max(1.0,tmax-(time.time()-t0))); nit+=info["it"]
        did=" "
        if jac_every and k%jac_every==0:
            w2,W2,h=jacobi_mix(w,W,sweeps=jac_sweeps); w,W=w2.to(dt),W2.to(dt); did="J"
        mt=e.metrics(U,w,W); j.update_multipliers(mt)
        if is_ok(mt) and (best is None or mt["leff"]<best[0]):
            best=(mt["leff"],U.clone(),w.clone(),W.clone(),mt)
            if out: save(WS/"work"/f"{out}.npz",*best[1:4])
        if log and k%log==0: print(f"  {tag}{k:3d}{did} eps={j.eps_w:.1e} err={mt['err']:.6f} leff={mt['leff']:.4f} L2={mt['lam2']:.2f} L1={mt['lam1']:.2f} Eg={mt['egap']:.4f} y={j.y:.2f} yE={j.yE:.1f} best={best[0] if best else float('nan'):.4f} it={nit} t={time.time()-t0:.0f}s",flush=True)
        if j.eps_w<=eps1:
            tail.append(info["F"])
            if len(tail)>ntail and tail[-ntail-1]-tail[-1]<ftail*ntail*tail[-1]: break
        if time.time()-t0>tmax: break
    return U,w,W,best

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--C",type=int,default=0); ap.add_argument("--out"); ap.add_argument("--tmax",type=float,default=200)
    ap.add_argument("--eps0",type=float,default=1e-2); ap.add_argument("--eps1",type=float,default=1e-5); ap.add_argument("--fac",type=float,default=0.8); ap.add_argument("--inner",type=int,default=400); ap.add_argument("--m",type=int,default=50)
    ap.add_argument("--jac",type=int,default=5); ap.add_argument("--log",type=int,default=5); ap.add_argument("--y",type=float,default=1.5); ap.add_argument("--rho",type=float,default=30.0)
    a=ap.parse_args(); e=Engine(); U,w,W=load(a.src,"cuda",F64)
    if a.C: U,w,W=fit_C(U,w,W,a.C)
    m=e.metrics(U,w,W); print(a.src,tuple(w.shape),"start",{k:round(v,5) for k,v in m.items()},flush=True)
    U,w,W,best=anneal(e,U,w,W,eps0=a.eps0,eps1=a.eps1,fac=a.fac,inner=a.inner,m=a.m,tmax=a.tmax,jac_every=a.jac,log=a.log,y=a.y,rho=a.rho,out=a.out)
    if best: print("BEST",a.out,tuple(w.shape),{k:round(v,6) for k,v in best[4].items()},flush=True)
    save(WS/"work"/f"{a.out}_last.npz",U,w,W)
