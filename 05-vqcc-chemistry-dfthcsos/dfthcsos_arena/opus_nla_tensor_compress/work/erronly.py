"""Error-only minimisation: how small can error_2 get for a given (R,B,C)?  L-BFGS (f32) on spheres x weights."""
import sys, time, math, argparse
from core import *

def init_random(R,B,C,seed,dev="cuda",loc=0.0,ws=0.3):
    g = torch.Generator(device=dev).manual_seed(seed)
    U = torch.randn(R,B,N,device=dev,generator=g)
    if loc>0:   # heavy-tailed -> localized vectors
        U = U*torch.rand(R,B,N,device=dev,generator=g)**loc
    U = U/U.norm(dim=2,keepdim=True)
    w = ws*torch.randn(R,B,C,device=dev,generator=g)/math.sqrt(C)
    return U,w

def optimise(e,U,w,maxit=3000,m=30,tmax=120,log=500,renorm=1000,verbose=True):
    R,B,C = w.shape; pk = Packer(R,B,C,with_W=False)
    def fun(x):
        Z,w,_ = pk.unpack(x); nrm = Z.norm(dim=2,keepdim=True); U = Z/nrm
        e2,gU,gw = e.err_fg(U,w)
        return float(e2), pk.pack(tangent(U,nrm,gU),gw)
    x = pk.pack(U,w); t0=time.time(); tot=0
    def cb(it,x,f,g,t):
        if verbose: print(f"    it {tot+it:6d} err={math.sqrt(f):.6f} |g|={float(g.norm()):.2e} t={time.time()-t0:.0f}s",flush=True)
        return False
    fprev=None
    while tot<maxit and time.time()-t0<tmax:
        x,f,info = minimize(fun,x,maxit=min(renorm,maxit-tot),m=m,cb=cb,cbevery=log,tmax=tmax-(time.time()-t0))
        tot+=info["it"]
        Z,w,_ = pk.unpack(x); U = Z/Z.norm(dim=2,keepdim=True)
        x = pk.pack(U,w)
        if info["why"]=="linesearch":
            if verbose: print("    linesearch stop",info)
            break
    return U.clone(),w.clone(),math.sqrt(f),tot,time.time()-t0

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--shapes",default="24,18,18"); ap.add_argument("--seeds",default="0")
    ap.add_argument("--maxit",type=int,default=3000); ap.add_argument("--tmax",type=float,default=120); ap.add_argument("--loc",type=float,default=0.0)
    ap.add_argument("--m",type=int,default=30); ap.add_argument("--log",type=int,default=500); ap.add_argument("--save",default="")
    a=ap.parse_args(); e=Engine()
    for sh in a.shapes.split(";"):
        R,B,C=map(int,sh.split(","))
        for s in map(int,a.seeds.split(",")):
            U,w=init_random(R,B,C,s,loc=a.loc)
            U,w,err,it,t=optimise(e,U,w,maxit=a.maxit,tmax=a.tmax,m=a.m,log=a.log)
            print(f"shape=({R},{B},{C}) RB={R*B} RBC={R*B*C} seed={s} loc={a.loc} err={err:.6f} it={it} t={t:.0f}s",flush=True)
            if a.save: save(WS/"work"/f"{a.save}_{R}_{B}_{C}_s{s}.npz",U,w,torch.zeros(R,C))
