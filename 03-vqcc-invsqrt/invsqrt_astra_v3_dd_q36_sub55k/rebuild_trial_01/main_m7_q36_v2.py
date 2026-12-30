# SPDX-License-Identifier: Apache-2.0
# Local adaptation for this 36-wire generator. See NOTICE.
#!/usr/bin/env python3
"""Adapted V3 circuit-generation utilities. See NOTICE for provenance."""
import json
import os
import sys
from pathlib import Path
import numpy as np

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["C1ADD"] = "1"
os.environ["C1UNDO"] = "1"
os.environ["C1CCZ"] = "1"

WORK = Path(__file__).resolve().parent
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m7_progs"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
import invsqrt_fw_fcpol as P
import invsqrt_fw_c1add as C1
from h1_cr_q36 import _reclaim
from bool_opt import prep_opt_prog, emit_prog_opt, emit_prog_hmr_erase

_PATCHED = False


def apply_c1_patches():
    global _PATCHED
    if not _PATCHED:
        P.apply()
        C1.apply(A, NW)
        C1.apply_undo(NW)
        _PATCHED = True


def load_main_progs_v2():
    specs = json.load(open(PROGS / "main_specs.json"))
    names = ["y3_pre16", "y3_xor_y4_pre15", "y4_xor_y5_pre14", "y5_post14", "y6_v6_0", "y6_v6_1"]
    progs = {}
    for nm in names:
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        ins = specs[nm]["inputs"]
        pr = prep_opt_prog(pr, len(ins))
        pr["inputs"] = ins
        progs[nm] = pr
    return progs


def _c1_add_specs(c, src_specs, tgt, cin=None, top_target=None):
    """Exact 1-clean-wire c1_add wrapper (uses 1 clean wire for top carry -> 1 CCX/bit instead of 2 CCX!).
    Handles ("inv", w) cleanly and appends top_target onto tgt if provided."""
    invs = []
    src = []
    for sp in src_specs:
        if sp == NW.ONE or sp is None:
            src.append(sp)
        elif isinstance(sp, tuple) and sp[0] == "inv":
            invs.append(sp[1])
            src.append(sp[1])
        else:
            src.append(sp)
    full_tgt = list(tgt) + ([top_target] if top_target is not None else [])
    for w in invs:
        c.x(w)
    C1.c1_add(c, src, full_tgt, cin)
    for w in reversed(invs):
        c.x(w)


def _main_digit_spec(pos, t, v):
    i = pos - t
    if i == 0 or i == 8:
        return NW.ONE
    if 1 <= i <= 7:
        return v[i - 1]
    return None


def _emit_frame_block(c, prog, ins, targets, dirty_base, invert_mode):
    """Self-inverse framing block (alloc t_m, compute prog(ins)->t_m, frame targets, HMR+ESOP erase t_m, free t_m)!
    Wrapped in BBEG/BEND so UNDO ALSO uses 0.5x HMR+ESOP erasure (not unitary uncompute)!
      invert_mode == 'pre_neg':  for w in targets: X(w); CX(t_m, w)    [inverse: CX(t_m, w); X(w)]
      invert_mode == 'post_neg': for w in targets: CX(t_m, w); X(w)    [inverse: X(w); CX(t_m, w)]
      invert_mode == 'flip':     for w in targets: CX(t_m, w)          [self-inverse!]
    """
    bid = len(c.blocks); c.blocks[bid] = None; c.ops.append(("BBEG", bid))
    t_m = c.alloc(1)[0]
    emit_prog_opt(c, prog, ins, t_m, dirty_base)
    if invert_mode == "pre_neg":
        for w in targets: c.x(w); c.cx(t_m, w)
    elif invert_mode == "post_neg":
        for w in targets: c.cx(t_m, w); c.x(w)
    else:
        for w in targets: c.cx(t_m, w)
    emit_prog_hmr_erase(c, prog, ins, t_m, dirty_base)
    c.free_([t_m])
    c.ops.append(("BEND", bid))

    # Build exact undo block (recomputes t_m, unframes targets, HMR+ESOP erases t_m!)
    save_ops, save_live, save_free = c.ops, c.live, list(c.free)
    c.ops = []
    t_u = c.alloc(1)[0]
    emit_prog_opt(c, prog, ins, t_u, dirty_base)
    if invert_mode == "pre_neg":
        for w in targets: c.cx(t_u, w); c.x(w)
    elif invert_mode == "post_neg":
        for w in targets: c.x(w); c.cx(t_u, w)
    else:
        for w in targets: c.cx(t_u, w)
    emit_prog_hmr_erase(c, prog, ins, t_u, dirty_base)
    c.free_([t_u])
    c.blocks[bid] = c.ops
    c.ops, c.live, c.free = save_ops, save_live, save_free


def _emit_y6_into_v2(c, progs, v, y7, dst, dirty_pool):
    """Toggle dst ^= y[6](v[1..6], y7) using 1 clean temp wire + 0.5x HMR+ESOP erasure (~29.5 Tof vs 76 Tof!)."""
    ins = [v[1], v[2], v[3], v[4], v[5], y7]
    t_m = c.alloc(1)[0]
    dp = [w for w in dirty_pool if w not in ins and w != dst and w != t_m and w != v[6]]
    # Branch v6 == 1 (5.0 + 1 + 0.5 = 6.5 Tof!)
    emit_prog_opt(c, progs["y6_v6_1"], ins, t_m, dp)
    c.ccx(v[6], t_m, dst)
    emit_prog_hmr_erase(c, progs["y6_v6_1"], ins, t_m, dp)
    # Branch v6 == 0 (19.0 + 1 + 3.0 = 23.0 Tof!)
    emit_prog_opt(c, progs["y6_v6_0"], ins, t_m, dp)
    c.x(v[6]); c.ccx(v[6], t_m, dst); c.x(v[6])
    emit_prog_hmr_erase(c, progs["y6_v6_0"], ins, t_m, dp)
    c.free_([t_m])


