import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference
from core import metrics_exact, decode_np, words_to_theta
from onebody2 import OneBody, anneal_onebody
ref = load_reference("work/reference.npz")
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"]
w = p["W"].astype(float); Wid = p["H2_I"] - w.sum(1)
m = metrics_exact(decode_np(words_to_theta(words), edges), w, Wid, ref, detail=True)
t = time.time()
wq = anneal_onebody(edges, m["h1p"], stages=int(sys.argv[1]), iters=200, mu0=float(sys.argv[2]), mu_mult=float(sys.argv[3]), log=print)
ob = OneBody(edges, m["h1p"], words=wq)
print("annealed+rounded e1", 1e3*ob.e1, time.time()-t, flush=True)
ob.descend(80, log=print)
print("after descend", 1e3*ob.e1, flush=True)
