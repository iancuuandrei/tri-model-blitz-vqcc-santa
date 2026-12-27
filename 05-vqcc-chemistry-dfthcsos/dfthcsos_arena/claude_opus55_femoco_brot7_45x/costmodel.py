# Copyright 2026 The claude_opus55_femoco_brot7_45x authors.
# SPDX-License-Identifier: Apache-2.0
"""Exact score model: official SpinFreeData_V1 heuristic + ANGLES estimates.

``score = lambda_eff * T_total * Q_total`` with

* ``T_total = T_angles + outer + inner + givens``  (official SpinFreeData_V1)
* ``Q_total = outer_p + inner_p + J*brot + max(outer_t, inner_t, ang_t)``

The heuristic part is computed by the verifier's own ``heuristic_costs``
(imported, not re-implemented).  ANGLES costs are *estimates* here; the
verifier's simulator count is the only authority and is used for receipts.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
_VER = str(BASE / "data" / "official" / "verifiers")
if _VER not in sys.path:
    sys.path.insert(0, _VER)

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402

N_ORB = 76
N_ANGLES = N_ORB - 1
QUBIT_CAP = 128
KEEP_BITS = 10
BASELINE_SCORE = 3355599588.3155375


def heuristic(R: int, B: int, C: int, brot: int) -> dict:
    """Mirror of ``dfthcsos.verify.heuristic_costs`` (same model calls)."""
    m = SpinFreeData_V1(R=R, B=B, C=C, N=N_ORB, chi=KEEP_BITS, beta=brot)
    oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
    out = dict(
        outer=int(m.outer_state_prep()),
        inner=int(m.inner_state_prep()),
        givens=int(m.givens_rotations()),
        qp=int(oq["persistent"]) + int(iq["persistent"]),
        qt=max(int(oq["temporary"]), int(iq["temporary"])),
        outer_t=int(oq["temporary"]),
        inner_t=int(iq["temporary"]),
    )
    out["T"] = out["outer"] + out["inner"] + out["givens"]
    return out


def n_sel(A: int) -> int:
    return (A - 1).bit_length()


def unary_angles(A: int, J: int) -> float:
    """Upper-bound unary QROM estimate (both passes): 2*K*(A-2)."""
    K = math.ceil(N_ANGLES / J)
    return 2.0 * K * max(0, A - 2)


@dataclass
class Score:
    score: float
    ratio: float
    T: float
    Q: int
    T_ang: float
    heur: dict


_HCACHE: dict = {}


def heuristic_cached(R: int, B: int, C: int, brot: int) -> dict:
    key = (R, B, C, brot)
    if key not in _HCACHE:
        _HCACHE[key] = heuristic(R, B, C, brot)
    return _HCACHE[key]


def score(R: int, B: int, C: int, brot: int, J: int, T_ang: float, ang_qubits: int,
          lam_eff: float = 48.0) -> Score:
    A = N_ORB + R * B
    h = heuristic_cached(R, B, C, brot)
    ang_t = ang_qubits - n_sel(A) - J * brot
    T = T_ang + h["T"]
    Q = h["qp"] + J * brot + max(h["qt"], ang_t)
    s = lam_eff * T * Q
    if ang_qubits > QUBIT_CAP:
        s = math.inf
    return Score(s, BASELINE_SCORE / s, T, Q, T_ang, h)


def best_unary(R: int, B: int, C: int, brot: int, lam_eff: float = 48.0) -> tuple[int, Score]:
    A = N_ORB + R * B
    ns = n_sel(A)
    best = None
    for J in range(1, 76):
        q = ns + J * brot + max(0, ns - 1)
        if q > QUBIT_CAP:
            break
        sc = score(R, B, C, brot, J, unary_angles(A, J), q, lam_eff)
        if best is None or sc.score < best[1].score:
            best = (J, sc)
    return best


if __name__ == "__main__":
    import itertools
    print("baseline check:", heuristic(65, 60, 60, 12))
    rows = []
    for brot in (7, 8, 10):
        for R, B, C in itertools.product((1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 65, 80),
                                          (12, 15, 16, 24, 31, 32, 40, 48, 60, 64, 76, 96, 128, 160, 200, 256, 320, 450),
                                          (1, 2, 4, 6, 8, 12, 16, 20, 26, 30, 40, 60, 76, 100, 150, 200, 300, 450)):
            if C > B or R * C < 290:
                continue
            try:
                J, sc = best_unary(R, B, C, brot)
            except ValueError:
                continue
            rows.append((sc.ratio, brot, R, B, C, J, sc.T, sc.Q, sc.T_ang, sc.heur["inner"], sc.heur["qt"]))
    rows.sort(reverse=True)
    print("ratio brot R B C J T Q T_ang inner qt")
    for r in rows[:60]:
        print("%.2f" % r[0], *r[1:])
