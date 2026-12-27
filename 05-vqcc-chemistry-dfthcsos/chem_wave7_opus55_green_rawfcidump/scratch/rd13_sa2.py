# R&D: two-body SA on the sibling basin (nearest rounding start), correctness + speed
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, encode, theta_to_words
from sa2 import SA2
ref = load_reference("work/reference.npz")
src = sys.argv[1]
if src == "sibling":
    d = np.load("../chem_neon_fullxor_cotrain/polish_9_127_45_pos.npz")
    V = d["V"].astype(np.float64); w = d["W"].astype(np.float64); V /= np.linalg.norm(V, axis=2, keepdims=True)
    edges = np.load("scratch/tree_rd1.npy")
    words = theta_to_words(encode(V.reshape(-1,76), edges)).reshape(9,127,75)
else:
    d = np.load(src); edges = d["edges"]; words = d["words"]; w = d["w"]
core = Core(ref, edges)
sa = SA2(core, words, w)
print("start e2", 1e3*sa.e2, flush=True)
if src == "sibling":
    sa.refit(300); print("refit", 1e3*sa.e2, flush=True)
T0, T1, ns, rounds = float(sys.argv[2]), float(sys.argv[3]), int(float(sys.argv[4])), int(sys.argv[5])
for rnd in range(rounds):
    t = time.time()
    e, pred, acc, tried = sa.anneal(ns, T0, T1, seed=rnd + 1)
    print(f"SA round {rnd}: exact {1e3*e:.4f} pred-best {1e3*pred:.4f} mHa, accepted {acc}/{tried} ({time.time()-t:.0f}s)", flush=True)
    sa.refit(200)
    print(f"  refit {1e3*sa.e2:.4f}", flush=True)
    np.savez("scratch/rd13_state.npz", words=sa.words, w=sa.w, edges=edges, e2=sa.e2)
