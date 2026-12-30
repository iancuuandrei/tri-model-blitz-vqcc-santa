# SPDX-License-Identifier: Apache-2.0
"""Path-following compression: (R,B,C) -> smaller B (backward elimination with refit) and/or C, restore feasibility with
Gauss-Newton on the residual, then re-minimise lambda_eff."""
import argparse
from run import *
from merge import eliminate
from newton import tr_newton

def shrink_B(U,w,W,B,frac=0.02):
    R=w.shape[0]; U,w=U.double(),w.double(); o=[eliminate(U[r],w[r],B,frac) for r in range(R)]
    return torch.stack([a[0] for a in o]),torch.stack([a[1] for a in o]),W.double()

def restore(e,U,w,target=0.0165,tmax=60,rel=1e-2,verbose=False):
    m=math.sqrt(float(e.err_fg(U.to(e.dt),w.to(e.dt),False)[0]))
    if m<=target: return U,w,m,0.0
    U,w,err,info=tr_newton(e,U.to(e.dt),w.to(e.dt),maxouter=10**6,maxcg=200,tmax=tmax,log=20 if verbose else 10**9,rel=rel,gn_until=1e-9,tol=1e-7,target=target)
    return U,w,err,info["time"]

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--src"); ap.add_argument("--path",help="B,C;B,C;..."); ap.add_argument("--tag"); ap.add_argument("--tmax",type=float,default=150); ap.add_argument("--trest",type=float,default=60)
    ap.add_argument("--eps0",type=float,default=1e-3); ap.add_argument("--eps1",type=float,default=1e-5); ap.add_argument("--fac",type=float,default=0.8); ap.add_argument("--m",type=int,default=50); ap.add_argument("--inner",type=int,default=400); ap.add_argument("--log",type=int,default=100); ap.add_argument("--target",type=float,default=0.0165)
    a=ap.parse_args(); e=Engine(); U,w,W=load(a.src,"cuda",F64); R=w.shape[0]
    for bc in a.path.split(";"):
        B,C=map(int,bc.split(","))
        if B<w.shape[1]: U,w,W=shrink_B(U,w,W,B)
        U,w,W=fit_C(U,w,W,C); m0=e.metrics(U,w,W); U,w,err,tr=restore(e,U,w,target=a.target,tmax=a.trest); m1=e.metrics(U,w,W)
        print(f"({R},{B},{C}) pruned err={m0['err']:.4f} -> restored err={err:.5f} ({tr:.0f}s) leff={m1['leff']:.1f}",flush=True)
        t=time.time(); U,w,W,best=anneal(e,U,w,W,eps0=a.eps0,eps1=a.eps1,fac=a.fac,inner=a.inner,m=a.m,tmax=a.tmax,log=a.log,out=f"{a.tag}_{R}_{B}_{C}")
        if best: U,w,W=best[1:4]; print(f"   BEST ({R},{B},{C}) RB={R*B} RBC={R*B*C}",{k:round(v,5) for k,v in best[4].items()},f"{time.time()-t:.0f}s",flush=True)
        else: print("   no feasible point; last",{k:round(v,5) for k,v in e.metrics(U,w,W).items()},flush=True); save(WS/"work"/f"{a.tag}_{R}_{B}_{C}_last.npz",U,w,W)
