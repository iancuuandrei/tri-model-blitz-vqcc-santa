# R&D: e1 polish on the public h1' (analysis only) and with my tree
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np
from common import load_reference
from core import metrics_exact, decode_np, words_to_theta
from onebody import polish_onebody
ref = load_reference("work/reference.npz")
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"]
w = p["W"].astype(float); Wid = p["H2_I"] - w.sum(1)
u = decode_np(words_to_theta(words), edges)
m = metrics_exact(u, w, Wid, ref, detail=True)
h1p = m["h1p"]
print("public e1", m["error_1"], "eig range", m["lam"].min(), m["lam"].max(), "sum lam^2", (m["lam"]**2).sum())
t = time.time()
wq, e = polish_onebody(h1p, edges, None, sweeps=int(sys.argv[1]) if len(sys.argv)>1 else 6, log=print)
print("from nearest rounding -> e1", e, "time", time.time()-t)
wq2, e2 = polish_onebody(h1p, edges, words[:76], sweeps=3, log=print)
print("from public words -> e1", e2)
