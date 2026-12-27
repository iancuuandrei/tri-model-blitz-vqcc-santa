# R&D: GPTQ group rounding on the sibling continuous basin
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, encode
from gptq import gptq_round
from fit import refit_weights
ref = load_reference("work/reference.npz")
d = np.load("../chem_neon_fullxor_cotrain/polish_9_127_45_pos.npz")
V = d["V"].astype(np.float64); w = d["W"].astype(np.float64)
V /= np.linalg.norm(V, axis=2, keepdims=True)
edges = np.load(sys.argv[1])
core = Core(ref, edges)
th0 = torch.tensor(encode(V.reshape(-1,76), edges).reshape(9,127,75), device="cuda")
w0 = torch.tensor(w, device="cuda")
t = time.time()
theta, wq, e = gptq_round(core, th0, w0, amp_thr=float(os.environ.get("AMP", 1e-2)), refit_iters=int(os.environ.get("RI", 400)))
print("gptq done", 1e3*e, "time", time.time()-t, flush=True)
h = np.pi/64
words = np.mod(np.rint(theta.cpu().numpy()/h).astype(np.int64), 128)
np.savez("scratch/rd6_gptq.npz", words=words, w=wq.cpu().numpy(), edges=edges)
Pk = core.pack(core.decode(torch.tensor(words*h, device="cuda")))
w1, e1 = refit_weights(core, Pk, wq, iters=800, log=print, tag=" final-free")
w2, e2 = refit_weights(core, Pk, wq, iters=800, nonneg=True, log=print, tag=" final-nonneg")
print("peak mem GB", torch.cuda.max_memory_allocated()/1e9)
