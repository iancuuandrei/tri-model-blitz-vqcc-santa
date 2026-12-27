# SPDX-License-Identifier: Apache-2.0
"""Small reversible XOR/AND circuits. A borrowed line is returned unchanged."""

from core import *
from logic import evaluate
import json
import invsqrt_fw_chiprog as CP
from functools import lru_cache


@lru_cache(None)
def program(nm):
    import formulae
    assert nm in ('w22','w23','w24','q18','q19','q20'),nm
    return getattr(formulae,nm)


def via(c, inputs, target, prog, borrow=(), initial_zero=True):
    """Expand a product DAG, borrowing a data line for a product if its influence is affine."""
    n = len(inputs)
    sched = (
        CP.schedule_acc(prog, n, len(c.free)) if initial_zero else CP.schedule(prog, n, len(c.free))
    )
    if sched:
        fun = CP.emit_acc if initial_zero else CP.emit
        fun(c, prog, inputs, [target], len(c.free), sched=sched)
        return
    if any(prog is program(name) for name in ('w22','q18','q19','q20')):
        from shears import emit
        return emit(c,inputs,target,prog)
    raise ValueError("unavailable product schedule")
