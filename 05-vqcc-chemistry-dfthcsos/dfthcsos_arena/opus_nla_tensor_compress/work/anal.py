"""Structure report: rotation bound 1/4*sum|Mtilde|, weight sparsity, active vectors/copies."""
import sys
from core import *
e=Engine("cuda",F64)
for f in sys.argv[1:]:
    U,w,W=load(f,"cuda",F64); R,B,C=w.shape; m=e.metrics(U,w,W); wB=W+w.sum(1)
    full=torch.cat([w,-wB.unsqueeze(1)],1); M=torch.bmm(full,full.transpose(1,2)); lb=0.25*float(M.abs().sum())
    print(f"\n{f} ({R},{B},{C}) err {m['err']:.6f} leff {m['leff']:.4f} Lam2 {m['lam2']:.2f}  rotation lower bound {lb:.2f} (ratio {m['lam2']/lb:.3f})")
    up=0.25*float((M.diagonal(dim1=1,dim2=2).clamp_min(0).sqrt().sum(1)**2).sum()); print("   worst-rotation bound %.1f"%up)
    aw=w.abs(); L1=aw.sum(1)+wB.abs()
    for t in (1e-6,1e-5,1e-4,1e-3): print("   frac |w|<%.0e : %.3f"%(t,float((aw<t).double().mean())),end="")
    print("\n   L1 per copy: quantiles", np.round(np.quantile(L1.cpu().numpy(),[0,.1,.25,.5,.75,.9,1]),4), " identity share |wB|/L1 %.3f"%float(wB.abs().sum()/L1.sum()))
    S=torch.bmm(U,U.transpose(1,2))**2; K=torch.bmm(w.transpose(1,2),torch.bmm(S,w)); ka=torch.einsum("rbc,rcd,rbd->rb",w,K,w)
    print("   vector importance k_a quantiles", ["%.1e"%x for x in np.quantile(ka.cpu().numpy(),[0,.05,.1,.25,.5,.75,.9,1])])
    ev=torch.linalg.eigvalsh(K).flatten().cpu().numpy(); print("   group spectra: #ev>1e-3 %d, >1e-4 %d, >1e-5 %d of %d"%((ev>1e-3).sum(),(ev>1e-4).sum(),(ev>1e-5).sum(),ev.size))
    a=U.reshape(-1,N).abs().sort(dim=1,descending=True)[0]; pr=1/(U.reshape(-1,N)**4).sum(1)
    print("   U participation ratio quantiles", np.round(np.quantile(pr.cpu().numpy(),[.05,.25,.5,.75,.95]),2), "frac |U|<1e-3 %.3f"%float((a<1e-3).double().mean()))
