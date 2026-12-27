# R&D only: tree design + nearest rounding + weight refit floor on a sibling continuous basin.
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, encode, decode_np, theta_to_words, words_to_theta
from tree import anneal_tree, initial_tree, edges_from_parent, proj_damage
from fit import e2sq, refit_weights
ref = load_reference("work/reference.npz")
d = np.load("../chem_neon_fullxor_cotrain/polish_9_127_45_pos.npz")
V = d["V"].astype(np.float64); w = d["W"].astype(np.float64)
V /= np.linalg.norm(V, axis=2, keepdims=True)
u = V.reshape(-1, 76); s = (w**2).sum(2).reshape(-1)
t = time.time()
edges, c = anneal_tree(u, s, iters=int(sys.argv[1]) if len(sys.argv)>1 else 3000, seed=7)
print("tree cost", c, "time", time.time()-t)
np.save("scratch/tree_rd1.npy", edges)
# public-like comparisons: balanced BFS tree in index order
par = np.array([-1]+[(k-1)//2 for k in range(1,76)]); order={k:[] for k in range(76)}
for k in range(1,76): order[par[k]].append(k)
eb = edges_from_parent(par, order); print("balanced binary cost", proj_damage(u, eb, s))
p0, o0 = initial_tree(u, s); print("MST cost", proj_damage(u, edges_from_parent(p0,o0), s))
core = Core(ref, edges)
for name, E in (("annealed", edges), ("balanced", eb)):
    core.set_tree(E)
    th = encode(u, E).reshape(9,127,75)
    words = theta_to_words(th)
    uq = decode_np(words_to_theta(words), E)
    Pk = core.pack(torch.tensor(uq.reshape(9,127,76), device="cuda"))
    wt = torch.tensor(w, device="cuda")
    e0 = float(torch.sqrt(e2sq(core, core.xmat(Pk, wt))))
    print(name, "nearest-round e2 mHa", 1e3*e0)
    w1, e1 = refit_weights(core, Pk, wt, iters=500, log=print, tag=name)
    w2, e2 = refit_weights(core, Pk, w1, iters=1500, log=print, tag=name)
    w3, e3 = refit_weights(core, Pk, wt, iters=1500, nonneg=True, log=print, tag=name+"+")
