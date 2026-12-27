import os, sys
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core
from dupl import make_pairs
ref = load_reference("work/reference.npz")
d = np.load(sys.argv[1]); V = d["V"]; w = d["W"]
edges = np.load(sys.argv[2]); k = int(sys.argv[3])
core = Core(ref, edges, R=9, B=127, C=w.shape[2])
U, Wn = make_pairs(core, V, w, edges, k)
np.savez(sys.argv[4], V=U, W=Wn, z=d["z"])
print("saved", flush=True)
