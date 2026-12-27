# Analysis only: can Metropolis SA (exact moves) recover the public coordinated optimum from a 5% +-1 perturbation?
import os, sys, time, math
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, amplitudes, words_to_theta
from pgls import PGLS
ref = load_reference("work/reference.npz")
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"][76:].reshape(9,127,75).copy(); w = p["W"].astype(np.float64)
frac = float(sys.argv[1])
rng = np.random.default_rng(5)
amp = amplitudes(words_to_theta(words.reshape(-1,75)), edges).reshape(words.shape)
sig = amp > 0.05
pick = sig & (rng.random(words.shape) < frac)
words[pick] = (words[pick] + rng.choice([-1, 1], size=int(pick.sum()))) % 128
core = Core(ref, edges, R=9, B=127, C=45)
pg = PGLS(core, words * math.pi / 64, w, nonneg=False)
pg.qmask[:] = True
pg.refit_weights_only(300); print("refit", 1e3*pg.e2, flush=True)
mode = sys.argv[2]
if mode == "sa":
    pg.run_sa(iters=int(sys.argv[3]), T0=float(sys.argv[4]), T1=float(sys.argv[5]), refit_every=3)
print("final", 1e3*pg.e2, flush=True)
