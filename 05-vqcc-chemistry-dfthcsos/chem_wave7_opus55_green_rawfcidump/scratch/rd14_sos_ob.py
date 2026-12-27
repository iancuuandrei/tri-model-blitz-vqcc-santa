# R&D: SOS offsets + one-body SA on my own continuous basin (two-body continuous for now)
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference, N
from core import metrics_exact
from sos import copies, fit_offsets, gap_terms
from onebody2 import OneBody, sa_onebody
ref = load_reference("work/reference.npz")
d = np.load(sys.argv[1]); V = d["V"]; w = d["W"]; V = V / np.linalg.norm(V, axis=2, keepdims=True)
edges = np.load(sys.argv[2])
X = copies(V, w); t = np.einsum("rcpp->rc", X)
t0 = time.time()
W = fit_offsets(ref["h"], X, t, float(ref["const"]), log=print)
Eg, pos, neg, h1p, lam = gap_terms(ref["h"], X, W, float(ref["const"]))
print(f"E_gap {Eg:.7f} pos {pos:.4f} neg {neg:.4f} lambda_eff~ {np.sqrt(Eg*(-float(ref['const'])+2*pos)):.5f}  ({time.time()-t0:.0f}s)", flush=True)
print("h1' eig range", lam.min(), lam.max(), "||h1'||", np.linalg.norm(h1p), "gaps<1e-2:", int((np.diff(lam)<1e-2).sum()), flush=True)
ob = OneBody(edges, h1p)
print("nearest e1", 1e3*ob.e1, flush=True)
for rnd in range(3):
    e = sa_onebody(ob, nsteps=4_000_000, T0=3e-6, T1=1e-9, pair_frac=0.3, seed=rnd + 1)
    print(f"SA round {rnd}: e1 {1e3*e:.4f}", flush=True)
np.savez("scratch/rd14_out.npz", W=W, ob_words=ob.words)
u_all = np.vstack([ob.rows(), V.reshape(-1, 76)])
m = metrics_exact(u_all, w, W, ref)
print({k: m[k] for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff", "pos_sum")}, flush=True)
