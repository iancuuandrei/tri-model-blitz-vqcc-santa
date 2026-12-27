# SPDX-License-Identifier: Apache-2.0
"""Universal lower bound on lambda_eff for ANY dfthcsos submission, and its check.

From the verifier's own formulas (dfthcsos/scoreinfra/dfthc_math.py):
  E_gap  = const + (sum|lam_j| - sum lam_j) + 1/2 sum_rc W_rc^2,  const = E_upper - ecore + eta*beta_1
  Lambda = sum|lam_j| + 1/4 sum_rc (||w_rc||_1 + |W_rc + sum_b w_b^rc|)^2
(i)  ||w_rc||_1 >= |sum_b w_b^rc| and |a| + |W + a| >= |W|      =>  Lambda_2 >= 1/4 ||W||^2
(ii) sum|lam| >= (sum|lam| - sum lam)/2                           =>  Lambda_1 >= neg/2
=>   2 Lambda >= neg + 1/2||W||^2 = E_gap - const
=>   lambda_eff^2 = E_gap (2 Lambda - E_gap) >= E_gap * (-const) > E_GAP_FLOOR * (-const)
S and beta_1 are fixed by the verifier (load_fixed_shifts), so const is a constant of the
competition; the bound holds for every (R, B, C), brot, J and every factorization.
Slack decomposition:  2 Lambda - (E_gap - const) = 2 sum_{lam>0} lam + 2 * triangle_slack.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402

ref = RF.load()
const = float(ref["const"])
floor = RF.E_GAP_FLOOR
lb2 = floor * (-const)
out = {"const": const, "beta_1": float(ref["beta_1"]), "ecore": float(ref["ecore"]),
       "E_upper": RF.E_UPPER, "eta": RF.ETA, "E_gap_floor": floor,
       "Lambda_lower_bound_at_floor": (floor - const) / 2,
       "lambda_eff_lower_bound": float(np.sqrt(lb2))}
print(json.dumps(out, indent=1))
for sub in sys.argv[1:]:
    w, Wid, edges, words = RF.load_submission(sub)
    brot = int(np.ceil(np.log2(words.max() + 1))) if words is not None else 7
    brot = 7 if brot < 7 else brot
    u_all = RF.decode(words / (1 << (brot - 1)), edges)
    m = RF.metrics(u_all, w, Wid, ref, detail=True)
    lam = m["lam"]
    pos = float(lam[lam > 0].sum())
    tri = 0.25 * np.sum((m["l1"] + np.abs(m["wB"])) ** 2) - 0.25 * np.sum(Wid ** 2)
    print(sub)
    print("  shape %s brot %d  lambda_eff %.8f  (bound %.8f, excess %.4f%%)" % (
        w.shape, brot, m["lambda_eff"], np.sqrt(lb2), 100 * (m["lambda_eff"] / np.sqrt(lb2) - 1)))
    print("  Lambda %.6f = (E_gap-const)/2 %.6f + sum_pos_lam %.6f + triangle slack %.3e" % (
        m["Lambda"], (m["E_gap"] - const) / 2, pos, tri))
    print("  E_gap - floor = %.3e;  lambda_eff if sum_pos_lam -> 0: %.6f" % (
        m["E_gap"] - floor, np.sqrt(m["E_gap"] * (2 * (m["Lambda"] - pos) - m["E_gap"]))))
