# SPDX-License-Identifier: Apache-2.0
"""Top-down initialisation: merge groups of a good large factorisation into R wide groups, then backward-eliminate
vectors with optimal (G-weighted) refits, keep C copies.  Linear offsets are carried through  m_r = w_r W_r."""
import argparse
from newton import *

def cluster(U,w,R,seed=0):
    R0=w.shape[0]
    if R>=R0: return [[i] for i in range(R0)]
    S=torch.bmm(U,U.transpose(1,2))**2; K=torch.bmm(w.transpose(1,2),torch.bmm(S,w)); ka=torch.einsum("rbc,rcd,rbd->rb",w,K,w).clamp_min(0).sqrt()
    # subspace overlap of (importance-weighted) rank-one dictionaries
    A=U.reshape(-1,N); k=ka.reshape(-1); O=((A@A.T)**8)*k.unsqueeze(1)*k.unsqueeze(0); B=w.shape[1]
    O=O.view(R0,B,R0,B).sum((1,3)); d=O.diagonal().sqrt(); O=(O/(d.unsqueeze(1)*d.unsqueeze(0))).cpu().numpy()
    cl=[[i] for i in range(R0)]; cap=-(-R0//R)
    while len(cl)>R:
        best=None
        for a in range(len(cl)):
            for b in range(a+1,len(cl)):
                if len(cl[a])+len(cl[b])<=cap*1.0:
                    s=O[np.ix_(cl[a],cl[b])].mean()
                    if best is None or s>best[0]: best=(s,a,b)
        if best is None:      # capacity dead-lock: merge two smallest
            o=sorted(range(len(cl)),key=lambda i:len(cl[i]))[:2]; best=(0,min(o),max(o))
        _,a,b=best; cl[a]+=cl[b]; cl.pop(b)
    return cl

def eliminate(Ur,wr,B,frac=0.04,ridge=1e-9):
    """keep B rows; each round drops the rows whose removal (after refit) hurts ||V^T V-G|| least (first order)."""
    n=Ur.shape[0]; S=(Ur@Ur.T)**2; act=torch.arange(n,device=Ur.device); rhs=S@wr; W=wr.clone(); I=torch.eye(n,dtype=F64,device=Ur.device)
    K=wr.T@rhs
    while len(act)>B:
        Si=torch.linalg.inv(S[act][:,act]+ridge*I[:len(act),:len(act)]); W=Si@rhs[act]
        cost=((W@K)*W).sum(1)/Si.diagonal(); k=max(1,min(len(act)-B,int(frac*len(act))))
        keep=torch.sort(torch.argsort(cost)[k:])[0]; act=act[keep]
    W=torch.linalg.solve(S[act][:,act]+ridge*I[:len(act),:len(act)],rhs[act]); return Ur[act],W

def merge_select(U,w,W,R,B,C,frac=0.04,verbose=False):
    U,w,W=U.double(),w.double(),W.double(); cl=cluster(U,w,R); R0,B0,C0=w.shape
    Un=torch.zeros(R,B,N,dtype=F64,device=U.device); wn=torch.zeros(R,B,C,dtype=F64,device=U.device); Wn=torch.zeros(R,C,dtype=F64,device=U.device)
    for r,g in enumerate(cl):
        Ur=U[g].reshape(-1,N); wr=torch.block_diag(*[w[i] for i in g]); Wr=torch.cat([W[i] for i in g])
        nz=wr.abs().amax(0)>1e-7; wr,Wr=wr[:,nz],Wr[nz]
        ua,wa=(Ur,wr) if Ur.shape[0]<=B else eliminate(Ur,wr,B,frac)
        n=ua.shape[0]
        if wa.shape[1]>C:       # truncate copies in the metric of V (keeps leading modes); offsets by projection
            Sa=(ua@ua.T)**2; Kc=wa.T@Sa@wa; ev,q=torch.linalg.eigh(Kc); q=q[:,-C:]; wa,Wr=wa@q,q.T@Wr
        Un[r,:n]=ua; wn[r,:n,:wa.shape[1]]=wa; Wn[r,:Wr.shape[0]]=Wr
        if n<B: Un[r,n:]=torch.nn.functional.normalize(torch.randn(B-n,N,dtype=F64,device=U.device),dim=1)
    return Un,wn,Wn

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--src",default="joint_base.npz"); ap.add_argument("--shapes",default="4,237,237"); ap.add_argument("--tmax",type=float,default=60)
    ap.add_argument("--rel",type=float,default=1e-2); ap.add_argument("--tag",default="mrg"); ap.add_argument("--target",type=float,default=0.0); ap.add_argument("--maxcg",type=int,default=300)
    a=ap.parse_args(); e=Engine(); U0,w0,W0=load(a.src,"cuda",F64)
    for sh in a.shapes.split(";"):
        R,B,C=map(int,sh.split(",")); t=time.time(); U,w,W=merge_select(U0,w0,W0,R,B,C); m=e.metrics(U,w,W); ti=time.time()-t
        U1,w1,err,info=tr_newton(e,U.float(),w.float(),maxouter=10**6,maxcg=a.maxcg,tmax=a.tmax,log=10**9,rel=a.rel,gn_until=1e-9,tol=1e-6,target=a.target or None)
        print(f"({R},{B},{C}) RB={R*B} RBC={R*B*C}: merged err {m['err']:.4f} leff {m['leff']:.2f} [{ti:.0f}s] -> error-only {err:.6f} {info}",flush=True)
        save(WS/"work"/f"{a.tag}_{R}_{B}_{C}_init.npz",U,w,W); save(WS/"work"/f"{a.tag}_{R}_{B}_{C}_err.npz",U1,w1,W)
