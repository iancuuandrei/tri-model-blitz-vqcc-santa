# R&D: iterated relax -> round -> exact local search cycles from a discrete table
import os, sys, time, math
for v in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"): os.environ[v]="2"
sys.path.insert(0, "src")
import numpy as np, torch
from common import load_reference
from core import Core
from pgls import PGLS
ref = load_reference("work/reference.npz")
d = np.load(sys.argv[1]); edges = d["edges"]
core = Core(ref, edges, R=9, B=127, C=d["w"].shape[2])
h = math.pi / 64
words = d["words"]
pg = PGLS(core, words * h, d["w"]); pg.qmask[:] = True
best = (pg.e2, pg.th.clone(), pg.w.clone())
print("start", 1e3*pg.e2, flush=True)
for cyc in range(int(sys.argv[2])):
    # relax all angles a little (continuous), then round to nearest and re-search
    pg.qmask[:] = False
    pg.refit_continuous(int(sys.argv[3]))
    e_rel = pg.e2
    changed = int((torch.round(pg.th / h) != torch.round(best[1] / h)).sum())
    pg.th = torch.round(pg.th / h) * h; pg.qmask[:] = True; pg.recompute(); e_round = pg.e2
    pg.refit_weights_only(150)
    for it in range(int(sys.argv[4])):
        n = pg.gls_iter(4096)
        if (it + 1) % 3 == 0: pg.refit_weights_only(150)
    print(f"cycle {cyc}: relaxed {1e3*e_rel:.3f} words changed {changed} rounded {1e3*e_round:.3f} -> searched {1e3*pg.e2:.4f} (best {1e3*min(best[0], pg.e2):.4f})", flush=True)
    if pg.e2 < best[0]:
        best = (pg.e2, pg.th.clone(), pg.w.clone())
        np.savez(sys.argv[5], words=pg.words().cpu().numpy(), w=pg.w.cpu().numpy(), edges=edges, e2=pg.e2)
    else:
        pg.th, pg.w = best[1].clone(), best[2].clone(); pg.recompute()
