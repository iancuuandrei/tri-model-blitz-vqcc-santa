"""Exact heuristic cost model of the dfthcsos score, imported from the official verifier package."""
from __future__ import annotations

import functools
import importlib.util
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
_OFFICIAL = HERE.parents[1] / "data" / "official" / "verifiers" / "dfthcsos" / "scoreinfra" / "costs_prepare.py"
_spec = importlib.util.spec_from_file_location("official_costs_prepare", _OFFICIAL)
_mod = importlib.util.module_from_spec(_spec)
import sys as _sys
_sys.modules["official_costs_prepare"] = _mod
_spec.loader.exec_module(_mod)
SpinFreeData_V1 = _mod.SpinFreeData_V1

N = 76
KEEP_BITS = 10
QUBIT_CAP = 128


@functools.lru_cache(maxsize=None)
def heuristic(R: int, B: int, C: int, brot: int):
    """(T_heur, persistent, temporary, parts) exactly as verify.heuristic_costs; None if the model raises."""
    try:
        m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=KEEP_BITS, beta=brot)
        oq, iq = m.outer_state_prep_qubit_cost(), m.inner_state_prep_qubit_cost()
        t_o, t_i, t_g = int(m.outer_state_prep()), int(m.inner_state_prep()), int(m.givens_rotations())
    except Exception:
        return None
    pers = int(oq["persistent"]) + int(iq["persistent"])
    temp = max(int(oq["temporary"]), int(iq["temporary"]))
    return t_o + t_i + t_g, pers, temp, (t_o, t_i, t_g)


def address_bits(R: int, B: int) -> int:
    return math.ceil(math.log2(N + R * B))


def q_total(R: int, B: int, C: int, brot: int, J: int, loader_qubits: int | None = None):
    h = heuristic(R, B, C, brot)
    if h is None:
        return None
    _, pers, temp, _ = h
    sel = address_bits(R, B)
    ang_temp = (QUBIT_CAP if loader_qubits is None else loader_qubits) - sel - J * brot
    return pers + J * brot + max(temp, ang_temp)


def score(lambda_eff: float, R: int, B: int, C: int, brot: int, J: int, ccx_per_pass: float) -> float:
    h = heuristic(R, B, C, brot)
    return lambda_eff * (h[0] + 2.0 * ccx_per_pass) * q_total(R, B, C, brot, J)


def ccx_budget(target: float, lambda_eff: float, R: int, B: int, C: int, brot: int, J: int) -> float:
    """Largest loader CCX/pass that still scores <= target."""
    h = heuristic(R, B, C, brot)
    q = q_total(R, B, C, brot, J)
    if h is None or q is None:
        return float("-inf")
    return (target / (lambda_eff * q) - h[0]) / 2.0
