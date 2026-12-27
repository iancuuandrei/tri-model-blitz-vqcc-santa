# SPDX-License-Identifier: Apache-2.0
"""Compare the packed-space metric with the unmodified official evaluator."""
import femoco as f
import guard

import json
import sys

import numpy as np

R = f.Ref()
print("M norm", R.meta["M_norm"], "g0", R.g0)
d = np.load(f.WORK / "eigval.npy")
tail = np.sqrt(np.cumsum(np.where(np.arange(len(d)) >= 0, d, 0)[::-1] ** 2)[::-1])
for mha in (20, 15, 12, 10, 5):
    print("Eckart-Young rank for", mha, "mHa:", int(np.argmax(tail < mha * 1e-3)))
print("tail mHa at rank", {k: round(1e3 * float(tail[k]), 3) for k in (250, 280, 290, 300, 310, 330, 350, 360, 380, 405, 432)})
print("negative eigenvalues", int((d < 0).sum()), "their norm mHa", 1e3 * float(np.linalg.norm(d[d < 0])))
out = {}
for name in sys.argv[1:] or f.TABLES:
    tab = f.load_table(f.TABLES[name])
    fast = f.metrics(R, tab["u"], tab["w"], tab["W"], tab["one"])
    slow = f.official(tab)
    diff = {k: float(fast[k] - slow[k]) for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")}
    th = f.angles_of(np.concatenate([tab["one"], tab["u"].reshape(-1, f.N)]), tab["edges"])
    back = f.dm.reconstruct_u_vectors(th / np.pi, tab["edges"])
    trip = float(abs(back - np.concatenate([tab["one"], tab["u"].reshape(-1, f.N)])).max())
    out[name] = dict(shape=tab["shape"], brot=tab["brot"], official={k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v)) for k, v in slow.items()}, fast_minus_official=diff, angle_round_trip=trip)
    print(name, tab["shape"], "b", tab["brot"], {k: round(float(v) * (1e3 if "error" in k else 1), 6) for k, v in slow.items()})
    print("   fast - official", diff, "angle round trip", trip, "peak GiB", round(guard.peak_gib(), 2), flush=True)
(f.WORK / "metric_check.json").write_text(json.dumps(out, indent=2))
