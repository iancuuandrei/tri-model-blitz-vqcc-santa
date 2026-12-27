# SPDX-License-Identifier: Apache-2.0
"""Official DF-THC metrics of a factorization + angle-word table (no kickmix needed).

Uses the official read-only ``dfthcsos.scoreinfra`` modules for every metric,
so numbers match ``verify.evaluate_words`` exactly; costs follow the official
``heuristic_costs`` formula (re-implemented through ``costs_prepare``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from .reference import VERIFIERS, N

if str(VERIFIERS) not in sys.path:
    sys.path.insert(0, str(VERIFIERS))
from dfthcsos.scoreinfra import reference as _R  # noqa: E402
from dfthcsos.scoreinfra.dfthc_math import (  # noqa: E402
    evaluate_dfthc_angle_words, evaluate_dfthc_vectors, symmetric_from_lower)
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402

_REF = None
_SHIFT = None


def official_ref():
    global _REF, _SHIFT
    if _REF is None:
        _REF = _R.load_reference(_R.check_fcidump())
        sh = _R.load_fixed_shifts()
        S = np.asarray(symmetric_from_lower(sh["Hsym_lower"], N), dtype=np.float64)
        beta_1 = float(sh["H1_I"]) - 0.5 * float(np.trace(S))
        _SHIFT = (S, beta_1)
    return _REF, _SHIFT


def native(w: np.ndarray, H2_I: np.ndarray):
    """(w, W) from the stored arrays: W = H2_I - sum_b w."""
    w = np.asarray(w, dtype=np.float64)
    return w, np.asarray(H2_I, dtype=np.float64) - w.sum(axis=1)


def metrics_words(words, tree_edges, brot, w, H2_I):
    ref, (S, beta_1) = official_ref()
    w, W = native(w, H2_I)
    return evaluate_dfthc_angle_words(np.asarray(words, dtype=np.int64), w, W, S, beta_1, ref,
                                      brot=int(brot), tree_edges=np.asarray(tree_edges, np.int64),
                                      energy_upper=_R.UPPER_ENERGY)


def metrics_vectors(u_all, w, H2_I):
    ref, (S, beta_1) = official_ref()
    w, W = native(w, H2_I)
    return evaluate_dfthc_vectors(u_all, w, W, S, beta_1, ref, energy_upper=_R.UPPER_ENERGY)


def heuristic(R, B, C, brot, chi=10):
    m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=chi, beta=brot)
    oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
    return dict(T=int(m.outer_state_prep() + m.inner_state_prep() + m.givens_rotations()),
                persistent=int(oq["persistent"] + iq["persistent"]),
                temporary=int(max(oq["temporary"], iq["temporary"])),
                outer_T=int(m.outer_state_prep()), inner_T=int(m.inner_state_prep()),
                givens_T=int(m.givens_rotations()))


def score(R, B, C, brot, J, lam_eff, ccx_per_pass, angles_qubits=128):
    h = heuristic(R, B, C, brot)
    A = N + R * B
    sel = (A - 1).bit_length()
    ang_temp = angles_qubits - sel - J * brot
    T = 2 * ccx_per_pass + h["T"]
    Q = h["persistent"] + J * brot + max(h["temporary"], ang_temp)
    return dict(T=T, Q=Q, score=lam_eff * T * Q, A=A, sel=sel, **{"heur_" + k: v for k, v in h.items()})


def main(path):
    with np.load(path, allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    brot = int(d.get("brot", 7))
    m = metrics_words(d["angle_words"], d["tree_edges"], brot, d["W"], d["H2_I"])
    R, B, C = d["W"].shape
    out = dict(shape=[R, B, C], brot=brot, **{k: (float(v) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in m.items()})
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
