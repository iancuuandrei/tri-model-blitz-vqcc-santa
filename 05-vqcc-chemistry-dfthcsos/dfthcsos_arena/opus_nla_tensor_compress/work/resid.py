"""Where does the residual live?  Spectrum + orbital-pair structure of E = sum v v^T - G for a saved factorisation."""
import sys
from core import *
e=Engine("cuda",F64); r=e.rows.cpu().numpy(); c=e.cols.cpu().numpy()
for f in sys.argv[1:]:
    U,w,W=load(f,"cuda",F64); U=U/U.norm(dim=2,keepdim=True); R,B,C=w.shape
    Phi=e.phi(U.view(-1,N)).view(R,B,P); V=torch.bmm(w.transpose(1,2),Phi).reshape(R*C,P); E=V.T@V-e.G
    ev=torch.linalg.eigvalsh(E).cpu().numpy(); s=np.sort(ev**2)[::-1]; cs=np.cumsum(s)/s.sum()
    print(f, "err %.5f"%np.sqrt(s.sum()), "| neg-part norm %.5f pos-part %.5f"%(np.sqrt((ev[ev<0]**2).sum()),np.sqrt((ev[ev>0]**2).sum())), "| modes for 50/90/99%% of err^2: %d %d %d"%tuple(np.searchsorted(cs,[.5,.9,.99])+1), "max|ev| %.2e"%np.abs(ev).max())
    En=(E*E).cpu().numpy(); dd=r==c
    print("   err^2 share: diag-diag %.3f diag-off %.3f off-off %.3f"%(En[np.ix_(dd,dd)].sum()/En.sum(), 2*En[np.ix_(dd,~dd)].sum()/En.sum(), En[np.ix_(~dd,~dd)].sum()/En.sum()))
    Gd=np.sqrt(np.clip(np.diag(e.G_np),0,None)); # Schwarz classes for pairs
    q=np.digitize(Gd,[1e-3,3e-3,1e-2,3e-2,1e-1,3e-1]); 
    row=En.sum(1); print("   pair classes by sqrt(G_pp) <1e-3,3e-3,1e-2,3e-2,.1,.3,>: count",np.bincount(q,minlength=7),"err^2 share",np.round(np.bincount(q,row,minlength=7)/En.sum(),3))
    ww=w.abs(); print("   |w| max %.2f  ||w||_F %.2f vs sqrt(trG) %.2f   cond proxy (|w|_F^2/trG) %.2f"%(float(ww.max()),float(w.norm()),math.sqrt(np.trace(e.G_np)),float(w.norm()**2)/np.trace(e.G_np)))
