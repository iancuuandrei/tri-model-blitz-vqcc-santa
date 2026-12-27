import os
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
import numpy as np
base = r"D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_neon_fullxor_cotrain/"
for f in ["boost_9_127_48_pos.npz", "chol_9_127_45_s42.npz", "polish_9_127_45_pos.npz", "fade_9_127_45.npz"]:
    d = np.load(base + f)
    print(f, {k: d[k].shape for k in d.files})
    for k in d.files:
        a = d[k]
        if a.ndim == 3 and a.shape[-1] == 76:
            u = a.reshape(-1, 76); u = u / np.linalg.norm(u, axis=1, keepdims=True)
            print("  ", k, "PR mean", (1/(u**4).sum(1)).mean(), "frac |u|<1e-3", (np.abs(u)<1e-3).mean())
        if a.ndim == 3 and a.shape[-1] != 76:
            print("  ", k, "w>=0 frac", (a>=0).mean(), "w==0", (a==0).mean())
pub = np.load(r"D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/chem_astra_8_127_50/public.npz")
u = pub["U"].reshape(-1,76); u = u/np.linalg.norm(u,axis=1,keepdims=True)
print("public U PR", (1/(u**4).sum(1)).mean())
# PR distribution
pr = 1/(u**4).sum(1)
print("public PR percentiles", np.percentile(pr, [5,25,50,75,95]))
# orbital usage: which orbitals carry mass
mass = (u**2).sum(0)
print("orbital mass top", np.argsort(-mass)[:10], np.round(np.sort(mass)[::-1][:10],1))
print("orbital mass bottom", np.round(np.sort(mass)[:10],2))
