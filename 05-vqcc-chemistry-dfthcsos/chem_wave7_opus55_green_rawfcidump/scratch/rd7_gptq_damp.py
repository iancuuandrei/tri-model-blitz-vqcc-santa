import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, encode
from gptq import group_round, refit_free
ref = load_reference("work/reference.npz")
d = np.load("../chem_neon_fullxor_cotrain/polish_9_127_45_pos.npz")
V = d["V"].astype(np.float64); w = d["W"].astype(np.float64)
V /= np.linalg.norm(V, axis=2, keepdims=True)
edges = np.load("scratch/tree_rd1.npy")
core = Core(ref, edges)
th0 = torch.tensor(encode(V.reshape(-1,76), edges).reshape(9,127,75), device="cuda")
w0 = torch.tensor(w, device="cuda")
frozen = torch.zeros(th0.shape, dtype=torch.bool, device="cuda")
for damp in [float(x) for x in sys.argv[1].split(",")]:
    th, ww = group_round(core, th0, w0, 0, frozen, damp=damp, amp_thr=1e-2)
    fz = frozen.clone(); fz[0] = True
    _, _, e = refit_free(core, th, ww, fz, iters=300, log=print, tag=f" damp {damp:g}")
    torch.cuda.empty_cache()
