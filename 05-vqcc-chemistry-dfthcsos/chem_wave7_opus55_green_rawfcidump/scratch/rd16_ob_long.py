# R&D: longer one-body search (multi-seed SA + co-adaptation) on the SOS-shaped C=45 basin
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference, N, E_GAP_FLOOR
from core import metrics_exact
from sos import copies, gap_terms
from onebody2 import OneBody, sa_onebody, coadapt_offsets
ref = load_reference("work/reference.npz")
d = np.load("work/sos45.npz"); V = d["V"]; w = d["W"]
r15 = np.load("scratch/rd15_out.npz"); W = r15["W"]; words0 = r15["ob_words"]
edges = np.load("work/q48_tree.npy")
X = copies(V, w); const = float(ref["const"])
Eg, pos, neg, h1p, lam = gap_terms(ref["h"], X, W, const)
ob = OneBody(edges, h1p, words=words0)
print("start e1", 1e3*ob.e1, flush=True)
best = (ob.e1, ob.words.copy(), W.copy())
for cyc in range(int(sys.argv[1])):
    for sd in range(3):
        ob2 = OneBody(edges, h1p, words=best[1].copy())
        e = sa_onebody(ob2, nsteps=6_000_000, T0=float(sys.argv[2]), T1=1e-10, pair_frac=0.4, seed=100*cyc + sd + 7)
        print(f"cycle {cyc} seed {sd}: SA e1 {1e3*e:.4f}", flush=True)
        if e < best[0]: best = (e, ob2.words.copy(), W.copy())
    ob = OneBody(edges, h1p, words=best[1].copy())
    W = coadapt_offsets(ob, ref["h"], X, W, const, E_GAP_FLOOR + 3e-4, rounds=2)
    Eg, pos, neg, h1p, lam = gap_terms(ref["h"], X, W, const)
    ob.set_h1p(h1p); ob.refresh()
    print(f"cycle {cyc}: coadapt e1 {1e3*ob.e1:.4f} E_gap {Eg:.6f} pos {pos:.4f}", flush=True)
    if ob.e1 < best[0]: best = (ob.e1, ob.words.copy(), W.copy())
    np.savez("scratch/rd16_out.npz", W=best[2], ob_words=best[1], e1=best[0])
print("best e1", 1e3*best[0], flush=True)
