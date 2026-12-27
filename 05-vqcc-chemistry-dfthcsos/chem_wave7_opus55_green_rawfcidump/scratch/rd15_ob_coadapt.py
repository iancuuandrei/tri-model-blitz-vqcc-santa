# R&D: one-body SA + offset co-adaptation on my SOS-shaped basin (two-body continuous)
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference, N, E_GAP_FLOOR
from core import metrics_exact
from sos import copies, gap_terms
from onebody2 import OneBody, sa_onebody, coadapt_offsets
ref = load_reference("work/reference.npz")
d = np.load(sys.argv[1]); V = d["V"]; w = d["W"]; W = d["Wid"]
edges = np.load(sys.argv[2])
X = copies(V, w); const = float(ref["const"])
Eg, pos, neg, h1p, lam = gap_terms(ref["h"], X, W, const)
print(f"start E_gap {Eg:.6f} pos {pos:.4f}", flush=True)
ob = OneBody(edges, h1p)
print("nearest e1", 1e3*ob.e1, flush=True)
e = sa_onebody(ob, nsteps=4_000_000, T0=3e-6, T1=1e-9, seed=1); print("SA e1", 1e3*e, flush=True)
for cyc in range(int(sys.argv[3])):
    W = coadapt_offsets(ob, ref["h"], X, W, const, E_GAP_FLOOR + 3e-4, log=print, rounds=2)
    Eg, pos, neg, h1p, lam = gap_terms(ref["h"], X, W, const)
    ob.set_h1p(h1p); ob.refresh(); print(f"cycle {cyc}: after W e1 {1e3*ob.e1:.4f} E_gap {Eg:.6f} pos {pos:.4f}", flush=True)
    e = sa_onebody(ob, nsteps=2_000_000, T0=1e-6, T1=1e-9, seed=cyc + 2); print(f"cycle {cyc}: SA e1 {1e3*e:.4f}", flush=True)
u_all = np.vstack([ob.rows(), V.reshape(-1, 76)])
m = metrics_exact(u_all, w, W, ref)
print({k: m[k] for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff", "pos_sum")}, flush=True)
np.savez("scratch/rd15_out.npz", W=W, ob_words=ob.words)
