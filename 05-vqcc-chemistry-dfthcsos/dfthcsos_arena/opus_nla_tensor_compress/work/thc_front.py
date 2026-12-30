"""Converged R=1 full-core error versus number of vectors A (lower envelope for every (R,B,C) with R*B=A)."""
import argparse
from newton import *; from thc_init import *
ap=argparse.ArgumentParser(); ap.add_argument("--A",default="436"); ap.add_argument("--tmax",type=float,default=200); ap.add_argument("--rel",type=float,default=5e-3)
ap.add_argument("--maxcg",type=int,default=400); ap.add_argument("--init",default="pool"); ap.add_argument("--seed",type=int,default=0); ap.add_argument("--tag",default="gn"); ap.add_argument("--log",type=int,default=40); ap.add_argument("--C",type=int,default=0)
a=ap.parse_args(); e=Engine(); L=g_factor(e); Lt=torch.tensor(L[:,:700].copy(),dtype=F64,device="cuda")
pool=pool_vectors(e,L) if a.init=="pool" else None
for A in map(int,a.A.split(",")):
    C=a.C or A; f=WS/"work"/f"{a.tag}_1_{A}_{C}_{a.init}{a.seed}.npz"
    if a.init=="pool":
        U=pivoted_select(e,Lt,pool,A)
    elif a.init=="cont":
        U,w,_=load(f,"cuda",F64); U=U[0]
    else:
        g=torch.Generator(device="cuda").manual_seed(a.seed); U=torch.randn(A,N,dtype=F64,device="cuda",generator=g)
        if a.init=="loc": U=U*torch.rand(A,N,dtype=F64,device="cuda",generator=g)**6
        U=U/U.norm(dim=1,keepdim=True)
    w=core_fit(e,U,C)
    U1,w1,err,info=tr_newton(e,U.view(1,A,N).float(),w.view(1,A,C).float(),maxouter=100000,maxcg=a.maxcg,tmax=a.tmax,log=a.log,rel=a.rel,gn_until=1e-9,tol=1e-5)
    U1=U1.double(); U1/=U1.norm(dim=2,keepdim=True)
    w4=core_fit(e,U1[0],C).view(1,A,C); e2,_,_=e.err_fg(U1,w4,False)
    print(f"A={A} C={C} init={a.init}{a.seed} err={err:.6f} exact-core={math.sqrt(float(e2)):.6f} |w|max={float(w4.abs().max()):.2f} {info}",flush=True)
    save(f,U1,w4,torch.zeros(1,C))
