# R&D only: compare QAT strategies on a sibling continuous basin (fixed tree from rd1).
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, encode, decode_np, theta_to_words, words_to_theta
from fit import e2sq, refit_weights
import qat
torch.manual_seed(0)
method = sys.argv[1]
ref = load_reference("work/reference.npz")
d = np.load("../chem_neon_fullxor_cotrain/polish_9_127_45_pos.npz")
V = d["V"].astype(np.float64); w = d["W"].astype(np.float64)
V /= np.linalg.norm(V, axis=2, keepdims=True)
edges = np.load(sys.argv[2]) if len(sys.argv) > 2 else np.load("scratch/tree_rd1.npy")
core = Core(ref, edges)
th0 = torch.tensor(encode(V.reshape(-1,76), edges).reshape(9,127,75), device="cuda", dtype=torch.float32)
w0 = torch.tensor(w, device="cuda", dtype=torch.float32)
t = time.time()
if method == "anneal":
    thq, wq = qat.anneal_penalty(core, th0, w0, stages=int(os.environ.get("ST", 24)), iters=int(os.environ.get("IT", 150)),
                                 mu0=float(os.environ.get("MU0", 1e-4)), mu_mult=float(os.environ.get("MUM", 1.6)))
elif method == "prog":
    thq, wq = qat.progressive(core, th0, w0, blocks=int(os.environ.get("BL", 40)), iters=int(os.environ.get("IT", 120)))
elif method == "ste":
    thq, wq = qat.ste(core, th0, w0, steps=int(os.environ.get("STEPS", 3000)))
print("method time", time.time()-t, flush=True)
Pk = core.pack(core.decode(thq.double()))
w1, e1 = refit_weights(core, Pk, wq.double(), iters=800, log=print, tag=" final-free")
w2, e2 = refit_weights(core, Pk, wq.double(), iters=800, nonneg=True, log=print, tag=" final-nonneg")
np.savez(f"scratch/rd2_{method}.npz", theta=thq.cpu().numpy(), w=w2.cpu().numpy(), edges=edges)
