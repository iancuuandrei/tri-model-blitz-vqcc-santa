# R&D: exact two-body word polish from nearest rounding on a sibling basin
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, encode, theta_to_words
from polish import TwoBodyState
ref = load_reference("work/reference.npz")
d = np.load("../chem_neon_fullxor_cotrain/polish_9_127_45_pos.npz")
V = d["V"].astype(np.float64); w = d["W"].astype(np.float64)
V /= np.linalg.norm(V, axis=2, keepdims=True)
edges = np.load(sys.argv[1]) if len(sys.argv) > 1 else np.load("scratch/tree_rd1.npy")
core = Core(ref, edges)
th = encode(V.reshape(-1,76), edges).reshape(9,127,75)
words = theta_to_words(th)
st = TwoBodyState(core, words, w)
print("start e2", st.e2, flush=True)
st.refit(iters=300, log=print)
rng = np.random.default_rng(0)
for s in range(int(os.environ.get("SW", 30))):
    t0 = time.time()
    n, old, new, pred = st.sweep(radius=int(os.environ.get("RAD", 2)), order=rng.permutation(9*127).astype(np.int32))
    e_ref = st.refit(iters=200)
    print(f"sweep {s}: moves {n} {1e3*old:.3f} -> {1e3*new:.3f} (pred {pred:.3e}) refit {1e3*e_ref:.3f} mHa  {time.time()-t0:.1f}s", flush=True)
    np.savez("scratch/rd4_state.npz", words=st.words, w=st.w, edges=edges, e2=st.e2)
    if n == 0: break
