# matrix-rank structure of G's leading modes, and baseline group structure (CPU, light)
import numpy as np, sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\dfthcsos_arena\opus_nla_tensor_compress")
import verify_compact as vc
ref=vc.load_ref(); G=ref["H2_mat"]; r,c,s=ref["rows"],ref["cols"],ref["scale_pair"]
ev,Q=np.linalg.eigh(G); ev=ev[::-1]; Q=Q[:,::-1]
def mat(v):
    M=np.zeros((76,76)); M[r,c]=v/s; M[c,r]=v/s; return M
print("k eig  |  effective matrix rank (participation) of eigvec, rank for 99.9% norm^2, contribution eig*(1-best rank-B) for B=18,28,48")
for k in [0,1,2,3,4,5,6,7,8,9,10,15,20,40,80,120,160,200,250,299]:
    l=np.sort(np.abs(np.linalg.eigvalsh(mat(Q[:,k]))))[::-1]; l2=l**2; cs=np.cumsum(l2)/l2.sum()
    print(k,"%.4f"%ev[k],"PR %.1f"%(l2.sum()**2/(l2**2).sum()),"r99.9 %d"%(np.searchsorted(cs,.999)+1), ["%.1e"%(ev[k]*(1-cs[B-1])) for B in (18,28,48)])
U,w,W=vc.load_factorization(vc.BASELINE); R,B,C=w.shape
nr=[]; 
for rr in range(R):
    S=(U[rr]@U[rr].T)**2; M=w[rr].T@S@w[rr]; e=np.linalg.eigvalsh(M)[::-1]; a=np.abs(w[rr]).sum(1)
    lam2=.25*((np.abs(W[rr]+w[rr].sum(0))+np.abs(w[rr]).sum(0))**2).sum()
    nr.append((np.trace(M),int((e>1e-4).sum()),int((e>1e-3).sum()),int((a>0.02*a.max()).sum()),lam2))
nr=np.array(nr); o=np.argsort(-nr[:,0]); print("baseline groups sorted by trace: [trace, rank>1e-4, rank>1e-3, #active vectors, Lambda2]"); print(np.round(nr[o],3))
print("sum trace %.3f (trG %.3f), sum rank>1e-4 %d, sum active %d"%(nr[:,0].sum(),np.trace(G),nr[:,1].sum(),nr[:,3].sum()))
