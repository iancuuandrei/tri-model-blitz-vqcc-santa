# Analysis only: robustness of the external public basin to angle rounding (diagnostic of what a 7-bit-feasible basin looks like)
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch, math
from common import load_reference
from core import Core
from fit import e2sq, refit_weights, E2Loss
ref = load_reference("work/reference.npz")
p = np.load("../chem_astra_8_127_50/public.npz")
edges = p["tree_edges"]; words = p["angle_words"][76:].reshape(9,127,75)
w = p["W"].astype(np.float64)
core = Core(ref, edges)
h = math.pi/64
th = torch.tensor(words*h, device="cuda", dtype=torch.float64)
wt = torch.tensor(w, device="cuda", dtype=torch.float64)
def e2_of(th, wt):
    with torch.no_grad():
        X = core.xmat(core.pack(core.decode(th.double())), wt.double()); return float(torch.sqrt(E2Loss.apply(X, core.G64)))
print("public e2", 1e3*e2_of(th, wt), flush=True)
Pk = core.pack(core.decode(th))
w_f, e_f = refit_weights(core, Pk, wt, iters=600, log=print, tag=" public free")
# random noise sensitivity
g = torch.Generator(device="cuda").manual_seed(0)
for scale in [0.25, 0.5, 1.0]:
    noise = (torch.rand(th.shape, generator=g, device="cuda", dtype=torch.float64) - 0.5) * h * scale
    thn = th + noise
    print(f"noise U(+-{scale/2:.3f}h): e2 w fixed {1e3*e2_of(thn, w_f):.3f}", flush=True)
    refit_weights(core, core.pack(core.decode(thn)), w_f, iters=400, log=print, tag=f" noise{scale}")
# continuous relaxation then nearest rounding
tht = th.clone().float().requires_grad_(True); qw = w_f.clone().float().requires_grad_(True)
opt = torch.optim.LBFGS([tht, qw], lr=1, max_iter=1500, history_size=30, tolerance_grad=1e-15, tolerance_change=1e-20, line_search_fn="strong_wolfe")
def clo():
    opt.zero_grad(); X = core.xmat(core.pack(core.decode(tht)), qw); l = E2Loss.apply(X, core.G32); l.backward(); return l
opt.step(clo)
thr = tht.detach().double(); wr = qw.detach().double()
print("relaxed e2", 1e3*e2_of(thr, wr), "max |dtheta|/h", float((thr-th).abs().max()/h), "rms/h", float((thr-th).pow(2).mean().sqrt()/h), flush=True)
thq = torch.round(thr/h)*h
print("nearest-round of relaxed: e2", 1e3*e2_of(thq, wr), " words changed vs public:", int((torch.round(thr/h) != torch.round(th/h)).sum()), flush=True)
refit_weights(core, core.pack(core.decode(thq)), wr, iters=600, log=print, tag=" relaxed->nearest")
