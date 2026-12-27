# Analysis: can h1' be driven to ~0 by the offsets W alone (public X's as a probe)?
import os, sys
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from scipy.optimize import nnls, lsq_linear
from common import load_reference
from core import metrics_exact, decode_np, words_to_theta
ref = load_reference("work/reference.npz")
h = ref["h"]; print("Tr h_c", np.trace(h), "||h_c||_F", np.linalg.norm(h), "eig h_c", np.linalg.eigvalsh(h)[[0,-1]])
print("bound |Tr h_c| <= sqrt(1126.1*521.85) =", np.sqrt(1126.1*521.85))
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"]
w = p["W"].astype(float); Wid = p["H2_I"] - w.sum(1)
u = decode_np(words_to_theta(words), edges)
m = metrics_exact(u, w, Wid, ref, detail=True)
X = m["X"].reshape(-1, 76, 76)  # 405
A = X.reshape(405, -1).T  # 5776 x 405
t = np.einsum("kii->k", X)
print("sum t^2", (t**2).sum())
Wls, res, rk, sv = np.linalg.lstsq(A, h.reshape(-1), rcond=None)
r = h - (A @ Wls).reshape(76, 76)
print("LS residual ||h - sum W X||_F", np.linalg.norm(r), "||W||^2/2", 0.5*(Wls**2).sum(), "rank", rk)
print("public ||h1'||_F", np.linalg.norm(m["h1p"]), "public W^2/2", 0.5*(Wid**2).sum())
# with constraint W <= -t (tight, PSD copies) where sign(t)
sg = np.sign(t)
# variable s>=1: W = -s t
B = -(A * t[None, :])
res = lsq_linear(B, h.reshape(-1), bounds=(1.0, np.inf), lsmr_tol='auto', max_iter=5000)
s = res.x; r2 = h - (B @ s).reshape(76,76)
print("tight-constrained residual", np.linalg.norm(r2), "W^2/2", 0.5*((s*t)**2).sum(), "s range", s.min(), s.max())
ev = np.linalg.eigvalsh(r2); print("residual eig range", ev[0], ev[-1], "sum|neg|", -ev[ev<0].sum(), "sum pos", ev[ev>0].sum())
