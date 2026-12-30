"""Error-only GN trust region for block shapes (R,B,C) from random / localized / baseline-derived starts."""
import argparse
from newton import *
from erronly import optimise

def init_loc(e,R,B,C,seed,pw=6.0,ws=1.0):
    g=torch.Generator(device="cuda").manual_seed(seed)
    U=torch.randn(R,B,N,device="cuda",generator=g)*torch.rand(R,B,N,device="cuda",generator=g)**pw
    U=U/U.norm(dim=2,keepdim=True); w=torch.randn(R,B,C,device="cuda",generator=g)
    return U, scale_w(e,U,w*ws)

def scale_w(e,U,w):
    """optimal global scale t of G ~ t * sum vv^T"""
    R,B,C=w.shape; Phi=e.phi(U.reshape(-1,N)).view(R,B,P); V=torch.bmm(w.transpose(1,2),Phi).reshape(-1,P)
    a=float(((V@e.G)*V).sum(dtype=F64)); b=float(((V@V.T)**2).sum(dtype=F64)); return w*math.sqrt(max(a/b,1e-12))

def init_base(e,R,B,C,seed=0):
    """keep the R heaviest baseline groups; in each keep the B most important vectors, refit C copies by SVD."""
    U0,w0,_=load(BASELINE,"cuda",F64); R0,B0,C0=w0.shape
    S=torch.bmm(U0,U0.transpose(1,2))**2; nrm=torch.einsum("rbc,rbd,rdc->r",w0,S,w0)
    keep=torch.argsort(nrm,descending=True)[:R]; Un,wn=[],[]
    for r in keep.tolist():
        Ur,wr,Sr=U0[r],w0[r],S[r]; act=list(range(B0))
        M=wr@wr.T
        while len(act)>B:       # drop the vector whose removal (with optimal re-fit) costs least
            Sa=Sr[act][:,act]; Si=torch.linalg.inv(Sa+1e-10*torch.eye(len(act),device="cuda",dtype=F64))
            Wa=Si@(Sr[act]@wr)                                    # refit weights on active set
            cost=(Wa**2).sum(1)/torch.diagonal(Si); act.pop(int(torch.argmin(cost)))
        Sa=Sr[act][:,act]; Wa=torch.linalg.solve(Sa+1e-10*torch.eye(len(act),device="cuda",dtype=F64),Sr[act]@wr)
        Lc=torch.linalg.cholesky(Sa+1e-10*torch.eye(len(act),device="cuda",dtype=F64)); u,s,vh=torch.linalg.svd(Lc.T@Wa,full_matrices=False)
        k=min(C,B); w2=torch.zeros(B,C,dtype=F64,device="cuda"); w2[:,:k]=torch.linalg.solve_triangular(Lc.T,u[:,:k]*s[:k],upper=True)
        Un.append(Ur[act]); wn.append(w2)
    return torch.stack(Un).float(),torch.stack(wn).float()

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--shapes",default="24,18,18"); ap.add_argument("--init",default="loc"); ap.add_argument("--seeds",default="0")
    ap.add_argument("--tmax",type=float,default=60); ap.add_argument("--rel",type=float,default=5e-3); ap.add_argument("--maxcg",type=int,default=300); ap.add_argument("--log",type=int,default=10**9); ap.add_argument("--tag",default="blk")
    a=ap.parse_args(); e=Engine()
    for sh in a.shapes.split(";"):
        R,B,C=map(int,sh.split(","))
        for s in map(int,a.seeds.split(",")):
            if a.init=="base": U,w=init_base(e,R,B,C)
            elif a.init=="cont": U,w,_=load(WS/"work"/f"{a.tag}_{R}_{B}_{C}_{s}.npz")
            else: U,w=init_loc(e,R,B,C,s,pw=6.0 if a.init=="loc" else 0.0)
            e0=math.sqrt(float(e.err_fg(U,w,False)[0]))
            U,w,err,info=tr_newton(e,U,w,maxouter=10**6,maxcg=a.maxcg,tmax=a.tmax,log=a.log,rel=a.rel,gn_until=1e-9,tol=1e-6)
            print(f"({R},{B},{C}) RB={R*B} RBC={R*B*C} RC={R*C} init={a.init}{s} err0={e0:.4f} err={err:.6f} {info}",flush=True)
            save(WS/"work"/f"{a.tag}_{R}_{B}_{C}_{s}.npz",U,w,torch.zeros(R,C))
