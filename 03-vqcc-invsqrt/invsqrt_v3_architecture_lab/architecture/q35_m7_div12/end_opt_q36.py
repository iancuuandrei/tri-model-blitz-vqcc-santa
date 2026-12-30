# SPDX-License-Identifier: Apache-2.0
"""Optimized Q = 36, m = 7 END Stage (`architecture/q35_m7_div12/`) integrating `router_opt`.

Drop-in replacement for `endpoint_opt.endpoint` using `architecture/router_opt/router_opt.py`:
  - `keep_alias=True`  (skip pre-DIV2 FOLD_K compatible): END.rotations = 100.50 T (-1.00 T = -36.0 pts vs skip 101.50 T!)
  - `keep_alias=False` (clean observable_lin):            END.rotations = 100.00 T (-1.50 T = -54.0 pts vs skip 101.50 T!)
  - `free_mode=3`      (when 3rd free wire is supplied):  END.rotations =  96.00 T / 95.00 T (-5.50 / -6.50 T!)
  - Preserves <= 4 arbitrary phase wires, 100% bit-exact observable, 0 affine_erase.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
ROUTER_OPT = ARCH / "router_opt"
for _p in (HERE, ROUTER_OPT, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from endpoint import recode as skip_recode  # noqa: E402
from endpoint_opt import unscale_opt  # noqa: E402
import router_opt as ropt  # noqa: E402


def endpoint_opt_ropt(
    c,
    F,
    v,
    reg,
    coeff,
    unscale_masks=None,
    keep_alias: bool = True,
    free_mode: int = 2,
    incoming_tab=None,
):
    """Drop-in END stage using certified `router_opt` (100.50 T keep_alias=True / 100.00 T clean / 95-96 T free3)."""
    c.tag("END")
    ledger = {}
    i = len(c.ops)
    word, restore = skip_recode(c, v, reg)

    def record(label):
        nonlocal i
        ledger[label] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)

    record("digits")
    if unscale_masks is None:
        unscale_masks = coeff.get("unscale_masks")
    assert unscale_masks is not None, "unscale_masks must be supplied via argument or coeff['unscale_masks']"
    flags, close = unscale_opt(c, F, word, v, reg[:2], unscale_masks)
    record("class")
    assert coeff["mode"] == 4
    if free_mode == 2:
        k9 = ropt.route_opt(c, flags, word, coeff, keep_alias=keep_alias)
    elif free_mode == 3:
        k9 = ropt.route_opt_free3(c, flags, word, coeff, keep_alias=keep_alias, incoming_tab=incoming_tab)
    else:
        raise ValueError(f"Unsupported free_mode={free_mode}")
    record("rotations")
    close(k9)
    record("unclass")
    restore()
    record("undigits")
    return ledger
