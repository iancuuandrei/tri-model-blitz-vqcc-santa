# R&D benchmark (analysis only): can the exact local search recover a ~20 mHa table from nearest rounding?
# start = nearest rounding of the continuous relaxation of the external public table (or a sibling basin).
import os, sys, time, math
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core, encode, theta_to_words
from fit import E2Loss, refit_weights
from gls import GLS
ref = load_reference("work/reference.npz")
mode = sys.argv[1]
h = math.pi/64
if mode == "public":
    p = np.load("../chem_astra_8_127_50/public.npz")
    edges = p["tree_edges"]; words = p["angle_words"][76:].reshape(9,127,75); w = p["W"].astype(np.float64)
    core = Core(ref, edges)
    if not os.path.exists("scratch/rd9_relaxed.npz"):
        tht = torch.tensor(words*h, device="cuda", dtype=torch.float32).requires_grad_(True)
        qw = torch.tensor(w, device="cuda", dtype=torch.float32).requires_grad_(True)
        opt = torch.optim.LBFGS([tht, qw], lr=1, max_iter=1500, history_size=30, tolerance_grad=1e-15, tolerance_change=1e-20, line_search_fn="strong_wolfe")
        def clo():
            opt.zero_grad(); X = core.xmat(core.pack(core.decode(tht)), qw); l = E2Loss.apply(X, core.G32); l.backward(); return l
        opt.step(clo)
        np.savez("scratch/rd9_relaxed.npz", theta=tht.detach().double().cpu().numpy(), w=qw.detach().double().cpu().numpy())
    d = np.load("scratch/rd9_relaxed.npz"); th = d["theta"]; w = d["w"]
    start_words = np.mod(np.rint(th/h).astype(np.int64), 128)
    print("words differing from public:", int((start_words != words).sum()), flush=True)
    nonneg = False
else:
    d = np.load("../chem_neon_fullxor_cotrain/polish_9_127_45_pos.npz")
    V = d["V"].astype(np.float64); w = d["W"].astype(np.float64); V /= np.linalg.norm(V, axis=2, keepdims=True)
    edges = np.load("scratch/tree_rd1.npy"); core = Core(ref, edges)
    start_words = theta_to_words(encode(V.reshape(-1,76), edges)).reshape(9,127,75)
    nonneg = True
g = GLS(core, start_words, w)
print("start e2", 1e3*g.e2, flush=True)
g.refit(400, nonneg); print("refit e2", 1e3*g.e2, flush=True)
g.run(iters=int(os.environ.get("IT", 300)), K0=int(os.environ.get("K0", 128)), refit_every=8, refit_iters=150, nonneg=nonneg, tag=" "+mode)
np.savez(f"scratch/rd9_{mode}_out.npz", words=g.words.cpu().numpy(), w=g.w.cpu().numpy(), edges=edges, e2=g.e2)
print("final", 1e3*g.e2, flush=True)
