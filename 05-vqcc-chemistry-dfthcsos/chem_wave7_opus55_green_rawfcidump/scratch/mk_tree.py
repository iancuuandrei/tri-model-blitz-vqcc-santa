import os, sys
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference
from sos import copies, gap_terms
from tree import anneal_perm, proj_damage
ref = load_reference("work/reference.npz")
d = np.load(sys.argv[1]); V = d["V"]; w = d["W"]
u2 = V.reshape(-1, 76) / np.linalg.norm(V.reshape(-1, 76), axis=1, keepdims=True); s = (w**2).sum(2).reshape(-1)
W = d["Wid"] if "Wid" in d.files else None
u1 = None
if W is not None:
    X = copies(V, w); _, _, _, h1p, _ = gap_terms(ref["h"], X, W, float(ref["const"]))
    lam, vecs = np.linalg.eigh(h1p); u1 = vecs.T
edges, c, perm = anneal_perm(u2, s, iters=int(sys.argv[3]), u1=u1, beta=float(sys.argv[4]))
np.save(sys.argv[2], edges); np.save(sys.argv[2].replace(".npy", "_perm.npy"), perm)
print("saved", sys.argv[2], c, flush=True)
