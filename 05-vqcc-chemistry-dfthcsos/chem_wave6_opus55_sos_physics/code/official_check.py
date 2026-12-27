# SPDX-License-Identifier: Apache-2.0
"""Cross-check with the verifier's OWN metric code (dfthc_math.evaluate_dfthc_angle_words).

Loads the packaged FCIDUMP through the official reader (SHA-checked; slow, ~10 min in pure
Python on a loaded machine), the fixed shifts, and evaluates a submission's words exactly as
verify.evaluate_words does (no kickmix needed: circuits are not simulated, the words come from
submission.npz['angle_words']).  Prints the official metrics and the universal-bound slack.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref as RF  # noqa: E402

sys.path.insert(0, str(RF.VERIFIERS))
from dfthcsos.scoreinfra import reference as OR  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words, symmetric_from_lower  # noqa: E402

sub = sys.argv[1]
brot = int(sys.argv[2]) if len(sys.argv) > 2 else 7
params = OR.load_factorization(sub)
params.update(OR.load_fixed_shifts())
ref = OR.load_reference(OR.check_fcidump())
w = np.asarray(params["W"], np.float64)
W = np.asarray(params["H2_I"], np.float64) - w.sum(axis=1)
S = np.asarray(symmetric_from_lower(params["Hsym_lower"], OR.ORBITALS), np.float64)
beta_1 = float(params["H1_I"]) - 0.5 * float(np.trace(S))
d = np.load(sub)
m = evaluate_dfthc_angle_words(d["angle_words"], w, W, S, beta_1, ref, brot=brot,
                               tree_edges=d["tree_edges"], energy_upper=OR.UPPER_ENERGY)
const = OR.UPPER_ENERGY - ref["ecore"] + ref["electrons"] * beta_1
lb = float(np.sqrt(3.914898 * (-const)))
out = {k: (float(v) if not isinstance(v, bool) else v) for k, v in m.items()}
out.update(const=float(const), lambda_eff_lower_bound=lb,
           bound_2Lambda_minus_Egap_plus_const=float(2 * m["Lambda"] - m["E_gap"] + const))
print(json.dumps(out, indent=1))
