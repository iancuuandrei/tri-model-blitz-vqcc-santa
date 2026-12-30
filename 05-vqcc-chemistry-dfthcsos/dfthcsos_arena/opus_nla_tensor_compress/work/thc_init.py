"""R=1 (single shared basis): pivoted selection from a candidate pool, exact PSD core, then L-BFGS refinement."""
import sys, time, math, argparse
from core import *
from erronly import optimise

def g_factor(e, tol=1e-9):
    ev,Q = np.linalg.eigh(e.G_np); k = ev>tol
    return (Q[:,k]*np.sqrt(ev[k]))[:, ::-1].copy()          # P x K, descending

def pool_vectors(e, L, nleaf=400, seed=0):
    U,_,_ = load(BASELINE,"cuda",F64); pool=[U.reshape(-1,N)]
    # eigenvectors of the leading exact DF leaves, weighted later by selection
    F = torch.tensor(L[:,:nleaf].T.copy(),dtype=F64,device="cuda")
    M = (F[:, e.unp]*e.fac.double()).view(nleaf,N,N)
    ev,Q = torch.linalg.eigh(M)
    v = Q.transpose(1,2).reshape(-1,N); a = ev.abs().reshape(-1)
    pool.append(v[a>2e-3]); pool.append(torch.eye(N,dtype=F64,device="cuda"))
    return torch.cat(pool)

def pivoted_select(e, Lt, pool, A):
    """greedy pivoted Cholesky / Gram-Schmidt on L^T phi(u): picks vectors that explain G best."""
    Phi = pool[:, e.rows]*pool[:, e.cols]*e.scale.double()
    Z = Phi@Lt                                             # n x K  (G-weighted features)
    Zn = Z.clone(); d = (Zn*Zn).sum(1); idx=[]; Qb=torch.zeros(A,Z.shape[1],dtype=F64,device="cuda")
    for k in range(A):
        i = int(torch.argmax(d)); idx.append(i)
        q = Z[i]-Qb[:k].T@(Qb[:k]@Z[i]); q = q-Qb[:k].T@(Qb[:k]@q); q = q/q.norm(); Qb[k]=q
        d = d-(Z@q)**2; d[idx]=-1
    return pool[idx]

def core_fit(e, U, C, ridge=1e-10):
    """Best PSD core for fixed vectors (R=1): M = S^-1 Phi G Phi^T S^-1, truncated to rank C."""
    Phi = U[:, e.rows]*U[:, e.cols]*e.scale.double()
    G = e.G.double() if e.dt!=F64 else e.G
    S,Vs = torch.linalg.eigh(Phi@Phi.T); k = S>ridge*S[-1]
    Qp = (Vs[:,k]/S[k].sqrt()).T@Phi                       # orthonormal basis of span(phi)
    H = Qp@G@Qp.T; ev,T = torch.linalg.eigh((H+H.T)/2)
    ev,T = ev.flip(0)[:C],T.flip(1)[:, :C]
    w = (Vs[:,k]/S[k].sqrt())@(T*ev.clamp_min(0).sqrt())
    if w.shape[1]<C: w = torch.cat([w,torch.zeros(w.shape[0],C-w.shape[1],dtype=F64,device="cuda")],1)
    return w

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--A",default="436"); ap.add_argument("--C",type=int,default=0); ap.add_argument("--tmax",type=float,default=100)
    ap.add_argument("--maxit",type=int,default=50000); ap.add_argument("--save",default="")
    a=ap.parse_args(); e=Engine(); L=g_factor(e); Lt=torch.tensor(L[:,:700].copy(),dtype=F64,device="cuda"); pool=pool_vectors(e,L); print("pool",pool.shape,flush=True)
    for A in map(int,a.A.split(",")):
        t=time.time(); U=pivoted_select(e,Lt,pool,A); C=a.C or A; w=core_fit(e,U,C)
        U3,w3=U.view(1,A,N),w.view(1,A,C); e2,_,_=e.err_fg(U3,w3,False); print(f"A={A} C={C} select+core err={math.sqrt(float(e2)):.6f} ({time.time()-t:.1f}s)",flush=True)
        U3,w3,err,it,tt=optimise(e,U3.float(),w3.float(),maxit=a.maxit,tmax=a.tmax,log=4000)
        w4=core_fit(e,U3[0].double()/U3[0].double().norm(dim=1,keepdim=True),C); e2,_,_=e.err_fg(U3,w4.view(1,A,C),False)
        print(f"A={A} C={C} refined err={err:.6f} it={it} t={tt:.0f}s  after exact core: {math.sqrt(float(e2)):.6f}",flush=True)
        if a.save: save(WS/"work"/f"{a.save}_1_{A}_{C}.npz",U3,w4.view(1,A,C),torch.zeros(1,C))
