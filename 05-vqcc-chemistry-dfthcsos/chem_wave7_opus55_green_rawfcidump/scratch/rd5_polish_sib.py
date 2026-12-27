# R&D: exact polish starting from a sibling progressive 7-bit table (~24 mHa floor)
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core
from polish import TwoBodyState
ref = load_reference("work/reference.npz")
d = np.load(sys.argv[1])
edges = d["tree_edges"]; words = d["angle_words"][76:].reshape(9,127,75)
w = d["W"].astype(np.float64)
core = Core(ref, edges)
st = TwoBodyState(core, words, np.maximum(w, 0))
print("start e2", 1e3*st.e2, flush=True)
st.refit(iters=600, log=print)
rng = np.random.default_rng(0)
rad = int(os.environ.get("RAD", 2))
for s in range(int(os.environ.get("SW", 40))):
    t0 = time.time()
    n, old, new, pred = st.sweep(radius=rad, order=rng.permutation(9*127).astype(np.int32))
    e_ref = st.refit(iters=300)
    print(f"sweep {s}: moves {n} {1e3*old:.3f} -> {1e3*new:.3f} (pred d(e2^2) {pred:.3e}, actual {new**2-old**2:.3e}) refit {1e3*e_ref:.3f} mHa  {time.time()-t0:.1f}s", flush=True)
    np.savez(sys.argv[2], words=st.words, w=st.w, edges=edges, e2=st.e2)
    if n == 0: break
