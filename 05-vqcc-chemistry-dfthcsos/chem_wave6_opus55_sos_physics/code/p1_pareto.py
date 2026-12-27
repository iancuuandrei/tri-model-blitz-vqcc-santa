# SPDX-License-Identifier: Apache-2.0
"""lambda_eff vs error_2 budget at FIXED public words (the e2 'exchange rate')."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402
from fw import FixedWords  # noqa: E402

sub = sys.argv[1]
eps_list = [float(e) for e in sys.argv[2].split(",")]
out = sys.argv[3]
w0, W0, edges, words = RF.load_submission(sub)
u_all = RF.decode(words / 64.0, edges)
R, B, C = w0.shape
fw = FixedWords(u_all[RF.N:].reshape(R, B, RF.N), u_all[:RF.N], w0, W0)
x = fw.x0.copy()
res = []
logf = open(out + ".log", "a")


def log(s):
    print(s, flush=True)
    logf.write(s + "\n")
    logf.flush()


for eps2 in eps_list:
    log("=== eps2 %.4f mHa" % (eps2 * 1e3))
    x, best, mu = fw.solve(eps1=0.02, eps2=eps2, x=x, outer=14, inner=250, log=log)
    if best is None:
        log("  infeasible")
        res.append(dict(eps2=eps2, feasible=False))
        continue
    x = best[1]
    w, W = fw.export(x)
    m = RF.metrics(u_all, w, W)
    m = {k: float(v) for k, v in m.items()}
    m["eps2"] = eps2
    res.append(m)
    log("  RESULT " + json.dumps(m))
    np.savez(out + "_e%04.1f.npz" % (eps2 * 1e3), w=w, Wid=W)
json.dump(res, open(out + ".json", "w"), indent=1)
