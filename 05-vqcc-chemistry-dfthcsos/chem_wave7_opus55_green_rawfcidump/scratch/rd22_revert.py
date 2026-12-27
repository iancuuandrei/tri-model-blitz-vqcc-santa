# Analysis only: 5%-perturbed public table, weights held at the public values (no refit),
# small-batch exact descent.  Does single-word search walk back to the coordinated optimum?
import os, sys, time, math
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, amplitudes, words_to_theta
from pgls import PGLS
ref = load_reference("work/reference.npz")
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words0 = p["angle_words"][76:].reshape(9,127,75).copy(); w = p["W"].astype(np.float64)
words = words0.copy()
rng = np.random.default_rng(5)
amp = amplitudes(words_to_theta(words.reshape(-1,75)), edges).reshape(words.shape)
sig = amp > 0.05
pick = sig & (rng.random(words.shape) < float(sys.argv[1]))
words[pick] = (words[pick] + rng.choice([-1, 1], size=int(pick.sum()))) % 128
core = Core(ref, edges, R=9, B=127, C=45)
pg = PGLS(core, words * math.pi / 64, w, nonneg=False)
pg.qmask[:] = True
print("perturbed", int(pick.sum()), "e2 (public weights)", 1e3*pg.e2, flush=True)
K = int(sys.argv[2])
for it in range(int(sys.argv[3])):
    n = pg.gls_iter(K, per_row=1)
    wn = pg.words().cpu().numpy()
    still = int((wn != words0).sum())
    if it % 5 == 0 or n == 0:
        print(f"it {it}: moves {n} e2 {1e3*pg.e2:.4f}  words differing from public {still}", flush=True)
    if n == 0: break
