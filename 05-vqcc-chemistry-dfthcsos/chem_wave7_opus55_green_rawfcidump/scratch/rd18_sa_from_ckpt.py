# R&D: finish quantization from a PGLS checkpoint, then GLS + Metropolis SA on the full table
import os, sys, time
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core
from pgls import PGLS
ref = load_reference("work/reference.npz")
d = np.load(sys.argv[1]); edges = d["edges"]
core = Core(ref, edges, R=9, B=127, C=d["w"].shape[2])
pg = PGLS(core, d["theta"], d["w"])
pg.qmask = torch.as_tensor(d["qmask"], device=core.dev)
pg.exact_round = True
print("loaded e2", 1e3*pg.e2, "quantized frac", float(pg.qmask.float().mean()), flush=True)
pg.quantize_more(1.0); pg.recompute(); print("all rounded", 1e3*pg.e2, flush=True)
for it in range(int(sys.argv[2])):
    n = pg.gls_iter(4096)
    if (it+1) % 3 == 0: pg.refit_weights_only(150)
    print(f"gls it {it}: moves {n} e2 {1e3*pg.e2:.4f}", flush=True)
def save(p):
    np.savez(sys.argv[3], theta=p.th.cpu().numpy(), qmask=p.qmask.cpu().numpy(), w=p.w.cpu().numpy(), words=p.words().cpu().numpy(), edges=edges, e2=p.e2)
save(pg)
pg.run_sa(iters=int(sys.argv[4]), T0=float(sys.argv[5]), T1=float(sys.argv[6]), save=save)
print("final", 1e3*pg.e2, flush=True)
