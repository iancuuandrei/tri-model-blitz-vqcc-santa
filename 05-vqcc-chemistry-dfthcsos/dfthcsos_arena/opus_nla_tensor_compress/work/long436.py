"""Long error-only push at A=436, R=1, full PSD core (superset of every shape with R*B<=436)."""
from newton import *; from thc_init import core_fit
import sys
e=Engine(); src=sys.argv[1]; tmax=float(sys.argv[2]); out=sys.argv[3]; rel=float(sys.argv[4]) if len(sys.argv)>4 else 1e-2
U,w,W=load(src,"cuda",F64); U=U[0]/U[0].norm(dim=1,keepdim=True); A=U.shape[0]
t0=time.time(); r=0
while time.time()-t0<tmax:
    w4=core_fit(e,U,A).view(1,A,A)                       # exact optimal core for the current vectors (variable projection)
    U1,w1,err,info=tr_newton(e,U.view(1,A,N).float(),w4.float(),maxouter=10**6,maxcg=500,tmax=min(120,tmax-(time.time()-t0)),log=10**9,rel=rel,gn_until=1e-9,tol=1e-9)
    U=U1[0].double(); U=U/U.norm(dim=1,keepdim=True); w4=core_fit(e,U,A).view(1,A,A); e2=float(e.err_fg(U.view(1,A,N),w4,False)[0]); r+=1
    print(f"round {r} err={err:.6f} exact-core={math.sqrt(e2):.6f} |w|max={float(w4.abs().max()):.2f} outer={info['outer']} t={time.time()-t0:.0f}s",flush=True)
    save(WS/"work"/f"{out}.npz",U.view(1,A,N),w4,torch.zeros(1,A))
