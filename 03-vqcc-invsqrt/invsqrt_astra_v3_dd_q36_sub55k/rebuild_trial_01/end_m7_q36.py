# SPDX-License-Identifier: Apache-2.0
# Local adaptation for this 36-wire generator. See NOTICE.
#!/usr/bin/env python3
"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""
import json
import math
import os
import sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"

WORK = Path(__file__).resolve().parent
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m7_progs"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
from h1_cr_q36 import emit_prog_1out, _reclaim


def load_end_progs():
    specs = json.load(open(PROGS / "main_specs.json"))
    progs = {}
    for nm in ("y4_end", "ret_v4"):
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        pr["inputs"] = specs[nm]["inputs"]
        progs[nm] = pr
    progs["v5_xor_y5"] = json.load(open(PROGS / "v5_xor_y5.prog.json"))
    return progs


def default_angles_u64():
    """Exact raw -2^-w turns for w = 4..36 (33 fine rotations) in 2^64-turn units."""
    return [(1 << 64) - (1 << (64 - w)) for w in range(4, 37)]


def _mcx_dirty(c, ctrls, dst, dp):
    """Unitary MCX(ctrls -> dst) for len(ctrls) in 0..4 using dirty wires dp (0 clean wires!)."""
    k = len(ctrls)
    if k == 0:
        c.x(dst)
    elif k == 1:
        c.cx(ctrls[0], dst)
    elif k == 2:
        c.ccx(ctrls[0], ctrls[1], dst)
    elif k == 3:
        d0 = dp[0]
        for _ in range(2):
            c.ccx(d0, ctrls[2], dst)
            c.ccx(ctrls[0], ctrls[1], d0)
    elif k == 4:
        d0, d1 = dp[0], dp[1]
        for _ in range(2):
            c.ccx(d1, ctrls[3], dst)
            c.ccx(d0, ctrls[2], d1)
            c.ccx(ctrls[0], ctrls[1], d0)
            c.ccx(d0, ctrls[2], d1)
    else:
        raise ValueError(f"Unsupported MCX arity {k}")


def _mcz_cond_clean(c, ctrls, m, q_clean):
    """Exact (-1)^(m & prod(ctrls)) for len(ctrls) in 0..4 using 1 clean |0> wire q_clean (0 dirty wires!).
    Cost: k<=2: 0 Tof; k=3: 0.5 Tof exp; k=4: 1.5 Tof exp!"""
    k = len(ctrls)
    if k == 0:
        c.neg(m)
    elif k == 1:
        c.z(ctrls[0], m)
    elif k == 2:
        c.cz(ctrls[0], ctrls[1], m)
    elif k == 3:
        c.cand_compute(ctrls[0], ctrls[1], q_clean, m)
        c.cz(q_clean, ctrls[2])
        c.cand_erase(ctrls[0], ctrls[1], q_clean, m)
    elif k == 4:
        c.cand_compute(ctrls[0], ctrls[1], q_clean, m)
        c.ccz(q_clean, ctrls[2], ctrls[3])
        c.cand_erase(ctrls[0], ctrls[1], q_clean, m)
    else:
        raise ValueError(f"Unsupported MCZ arity {k}")


def _cyclic_shift_left_by_1(c, ctrl, qs):
    for i in range(len(qs) - 1):
        c.cswap(ctrl, qs[i], qs[i + 1])


def _cyclic_shift_right_by_1(c, ctrl, qs):
    for i in range(len(qs) - 2, -1, -1):
        c.cswap(ctrl, qs[i], qs[i + 1])


def _cyclic_shift_left_by_2(c, ctrl, qs):
    L = len(qs)
    assert L % 2 == 1
    idx = 0
    for _ in range(L - 1):
        nxt = (idx + 2) % L
        c.cswap(ctrl, qs[idx], qs[nxt])
        idx = nxt


def _cyclic_shift_right_by_2(c, ctrl, qs):
    L = len(qs)
    pairs = []
    idx = 0
    for _ in range(L - 1):
        nxt = (idx + 2) % L
        pairs.append((qs[idx], qs[nxt]))
        idx = nxt
    for a, b in reversed(pairs):
        c.cswap(ctrl, a, b)


