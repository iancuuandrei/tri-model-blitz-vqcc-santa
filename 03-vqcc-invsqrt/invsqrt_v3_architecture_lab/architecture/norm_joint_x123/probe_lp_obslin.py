# SPDX-License-Identifier: Apache-2.0
"""Quick exact 3.13M LP sweep over observable_lin (keep_alias=False) and fmask variants."""
import os, sys, time
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from pathlib import Path
import numpy as np

ARCH = Path(__file__).resolve().parent.parent
for _p in (str(ARCH / "router_opt"), str(ARCH / "q36_back_end"), str(ARCH / "council58" / "skip"),
           str(ARCH / "council58" / "skip" / "vendor"), str(ARCH / "q35_q36_u19")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import math
import build_q36_back_end as bq, endpoint_opt as eo, router_opt as ro, exact_lp_3m as lp, bm_opt
from numeric import reference
from exception import adjust_pre_div2, offset
from folded import correction

def phase_charge(margin, rots=33):
    if margin <= 0: return 999.0
    eps = math.pi * margin / (2**64) / rots
    return rots * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

t0 = time.time()
cfg = bq.load_config(ARCH / "q36_back_end" / "champion_config.json")
taps = {k: tuple(v) for k, v in cfg["taps"].items()}
x = np.arange(1, 3133453, dtype=np.int64)
k_r, q, P, D_in, k_orig = adjust_pre_div2(x)
corr = correction()
u = 2 * P + corr[(P >> 7) + 2048]
y, r = bm_opt.adjusted(q, u, k_r, taps=taps)
target, tol = reference(x)
off_u = offset(x).astype(np.uint64) << np.uint64(61)

for name, obs_fn in [
    ("skip_obs (alias=T, fmask=3)", lambda: eo.observable(y, k_r, fmask=3)),
    ("obs_lin  (alias=F, fmask=3)", lambda: ro.observable_lin(y, k_r, fmask=3)),
    ("obs_lin  (alias=F, fmask=0)", lambda: ro.observable_lin(y, k_r, fmask=0)),
    ("obs_lin  (alias=F, fmask=1)", lambda: ro.observable_lin(y, k_r, fmask=1)),
    ("obs_lin  (alias=F, fmask=2)", lambda: ro.observable_lin(y, k_r, fmask=2)),
    ("obs_lin  (alias=F, fmask=5)", lambda: ro.observable_lin(y, k_r, fmask=5)),
    ("obs_lin  (alias=F, fmask=6)", lambda: ro.observable_lin(y, k_r, fmask=6)),
    ("obs_lin  (alias=F, fmask=7)", lambda: ro.observable_lin(y, k_r, fmask=7)),
    ("skip_obs (alias=T, fmask=0)", lambda: eo.observable(y, k_r, fmask=0)),
    ("skip_obs (alias=T, fmask=1)", lambda: eo.observable(y, k_r, fmask=1)),
    ("skip_obs (alias=T, fmask=2)", lambda: eo.observable(y, k_r, fmask=2)),
    ("skip_obs (alias=T, fmask=4)", lambda: eo.observable(y, k_r, fmask=4)),
    ("skip_obs (alias=T, fmask=5)", lambda: eo.observable(y, k_r, fmask=5)),
    ("skip_obs (alias=T, fmask=6)", lambda: eo.observable(y, k_r, fmask=6)),
    ("skip_obs (alias=T, fmask=7)", lambda: eo.observable(y, k_r, fmask=7)),
]:
    w = obs_fn()
    m_val, widx, _, _, _, it = lp.solve_lp_3m_exact(w, k_r, target, tol, off_units=off_u)
    ch = phase_charge(m_val, 33)
    print(f"{name:30s}: margin={m_val:>10,d} (worst_x={widx+1}), phase={ch:.6f} T (it={it})", flush=True)
print(f"Done in {time.time()-t0:.1f}s")
