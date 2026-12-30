"""Full-domain 3,133,452-input LP check for Arch G (d=14,15; f=5,6)."""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(ARCH / "chair" / "fusion36"))
sys.path.insert(0, str(ARCH / "new_linear"))

from screen import inputx, tapered, second, N
from numeric import main
from router import observable
from check_G import arch_G_exact
from full_screen import load_ref, lp_fit_full

t, tol = load_ref()
code_arr = np.array([0, 1, 2], dtype=np.int64)
out = []
for f, depth, c_b, sh in [(5, 15, 5, -1), (6, 14, 4, -3), (6, 15, 5, -1)]:
    w_all = np.empty(N, np.int64)
    e_all = np.empty(N, np.int64)
    oob = 0
    for i in range(0, N, 65536):
        xx = np.arange(i + 1, min(i + 65536, N) + 1, dtype=np.int64)
        ka, nn, qq, dd, gg = inputx(xx)
        code = code_arr[np.maximum(0, ka - 7)]
        D = ~tapered(gg, dd, 5, 12, f, "round")[0]
        P = second(D, dd) ^ code
        U, _ = arch_G_exact(P, depth, c_b, sh)
        oob += int(np.sum((U < -(1 << 19)) | (U >= (1 << 19))))
        y, _ = main(qq, np.clip(U, -524288, 524287))
        obs = observable(y, ka) ^ (((1 ^ (y >> 5) ^ (y >> 6) ^ (y >> 13) ^ (y >> 14)) & (ka == 9)) << 11)
        e_all[i : i + len(xx)] = ((obs.astype(np.uint64) << 28) - t[i : i + len(xx)]).view(np.int64)
        w_all[i : i + len(xx)] = obs
    fit = lp_fit_full(w_all, e_all, tol)
    rec = dict(f=f, depth=depth, cubic_bits=c_b, shift=sh, oob=oob, **fit)
    out.append(rec)
    print(f"G f={f} d={depth} c={c_b} sh={sh}: oob={oob} fail={fit['actual_failed']} slack={fit['min_slack']} charge={fit['charge']} ratio={fit['max_ratio']:.4f}", flush=True)
(HERE / "arch_G_full.json").write_text(json.dumps(out, indent=2) + "\n")
