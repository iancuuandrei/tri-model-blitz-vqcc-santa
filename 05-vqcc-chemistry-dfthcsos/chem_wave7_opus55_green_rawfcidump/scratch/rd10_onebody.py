# R&D: vectorized one-body local search + ILS on the public h1' (analysis only)
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference
from core import metrics_exact, decode_np, words_to_theta
from onebody2 import OneBody
ref = load_reference("work/reference.npz")
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"]
w = p["W"].astype(float); Wid = p["H2_I"] - w.sum(1)
m = metrics_exact(decode_np(words_to_theta(words), edges), w, Wid, ref, detail=True)
t = time.time()
ob = OneBody(edges, m["h1p"])
print("nearest e1", 1e3*ob.e1, flush=True)
ob.descend(60, log=print)
print("descend done", 1e3*ob.e1, time.time()-t, flush=True)
ob.ils(rounds=int(sys.argv[1]) if len(sys.argv)>1 else 20, kick=60, log=print)
print("ils done", 1e3*ob.e1, time.time()-t, flush=True)
