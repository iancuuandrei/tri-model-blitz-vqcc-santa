import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference, N, P
from core import Core, encode, theta_to_words
from gls import GLS, circle_coeffs
ref = load_reference("work/reference.npz")
d = np.load("../chem_neon_fullxor_cotrain/polish_9_127_45_pos.npz")
V = d["V"].astype(np.float64); w = d["W"].astype(np.float64); V /= np.linalg.norm(V, axis=2, keepdims=True)
edges = np.load("scratch/tree_rd1.npy"); core = Core(ref, edges)
words = theta_to_words(encode(V.reshape(-1,76), edges)).reshape(9,127,75)
g = GLS(core, words, w)
def sync(): torch.cuda.synchronize()
th = g.theta().reshape(-1, 75)
sync(); t = time.time()
for r0 in range(0, 40*10, 40):
    u, Bc, Cc = circle_coeffs(core, th[r0:r0+40])
sync(); print("circle_coeffs x10 chunks", time.time()-t, flush=True)
sync(); t = time.time()
bd = g.best_moves(per_row=3)
sync(); print("best_moves total", time.time()-t, flush=True)
