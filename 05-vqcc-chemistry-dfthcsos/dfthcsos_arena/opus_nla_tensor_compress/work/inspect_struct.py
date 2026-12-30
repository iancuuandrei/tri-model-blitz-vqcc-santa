# structure of G / h1 / S in the given orbital basis: locality, trace, etc.
import numpy as np, sys
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\dfthcsos_arena\opus_nla_tensor_compress")
import verify_compact as vc
ref = vc.load_ref(); G = ref["H2_mat"]; rows, cols, sc = ref["rows"], ref["cols"], ref["scale_pair"]
d = np.zeros((76,76)); 
diag = np.where(rows==cols)[0]
print("G_iiii (self-repulsion) sorted:", np.round(np.sort(np.diag(G)[diag])[::-1],3))
offd = np.diag(G)[rows!=cols]
print("G_(ij)(ij) offdiag: max %.4f, median %.2e, frac<1e-4 %.3f" % (offd.max(), np.median(offd), np.mean(offd<1e-4)))
print("trace diag part %.3f, offdiag part %.3f" % (np.diag(G)[diag].sum(), offd.sum()))
Gd = G[np.ix_(diag,diag)]; print("||G||_F %.4f of which density-density block %.4f" % (np.linalg.norm(G), np.linalg.norm(Gd)))
for t in (1e-2,1e-3,1e-4,1e-5): print("frac |G|>%.0e: %.4f" % (t, np.mean(np.abs(G)>t)))
ev = np.linalg.eigvalsh(ref["h1_base"]); print("h1_base eig", np.round(ev,3))
print("S eig", np.round(np.linalg.eigvalsh(ref["S"]),3))
print("const", vc.E_UPPER - float(ref["ecore"]) + 113*float(ref["beta_1"]))
s = np.load(vc.BASELINE); U = s["U"].astype(float); U/=np.linalg.norm(U,axis=2,keepdims=True)
a = np.sort(np.abs(U.reshape(-1,76)),axis=1)[:,::-1]
print("baseline U: mean cum weight of top-k comps:", {k: round(float((a[:,:k]**2).sum(1).mean()),4) for k in (1,2,4,8,16,32,48)})
print("baseline participation ratio: ", np.round(np.percentile(1/(U.reshape(-1,76)**4).sum(1),[5,25,50,75,95]),2))
