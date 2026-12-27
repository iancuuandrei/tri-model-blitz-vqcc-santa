import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference
from core import metrics_exact, decode_np, words_to_theta
from onebody2 import OneBody, sa_onebody
ref = load_reference("work/reference.npz")
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"]
w = p["W"].astype(float); Wid = p["H2_I"] - w.sum(1)
m = metrics_exact(decode_np(words_to_theta(words), edges), w, Wid, ref, detail=True)
ob = OneBody(edges, m["h1p"])
print("nearest e1", 1e3*ob.e1, flush=True)
T0 = float(sys.argv[1]); T1 = float(sys.argv[2]); ns = int(float(sys.argv[3])); pf = float(sys.argv[4])
for rnd in range(int(sys.argv[5])):
    t = time.time()
    e = sa_onebody(ob, nsteps=ns, T0=T0, T1=T1, pair_frac=pf, seed=rnd + 1)
    print(f"SA round {rnd}: e1 {1e3*e:.4f} mHa ({time.time()-t:.0f}s)", flush=True)
    ob.descend(30)
    print(f"  + descend: {1e3*ob.e1:.4f}", flush=True)
    np.save("scratch/rd12_words.npy", ob.words)
