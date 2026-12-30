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

WORK = Path(__file__).resolve().parent
SRC = WORK / "v155_src/srcM"
TOOLS = WORK / "v155_src/tools"
PROGS = WORK / "m7_progs"
for p in (WORK, SRC, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import invsqrt_fc_kit as K
from end_m7_q36 import default_angles_u64, _mcx_dirty, _mcz_cond_clean
from bool_opt import prep_opt_prog, emit_prog_opt, emit_prog_hmr_erase


def load_end_progs_v2():
    specs = json.load(open(PROGS / "main_specs.json"))
    progs = {}
    for nm in ("y4_end", "ret_v4"):
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        ins = specs[nm]["inputs"]
        pr = prep_opt_prog(pr, len(ins))
        pr["inputs"] = ins
        progs[nm] = pr
    for nm in ("v5_xor_y5", "ret_v3"):
        pr = json.load(open(PROGS / f"{nm}.prog.json"))
        ins = pr["inputs"]
        pr = prep_opt_prog(pr, len(ins))
        pr["inputs"] = ins
        progs[nm] = pr
    return progs


def _stage1_cyclic4_fwd(c, groups6, c1, c2):
    for w0, w1, w2, w3 in groups6:
        c.cx(w0, w2); c.cx(w1, w3)
    c.cx(c1, c2)
    for w0, w1, w2, w3 in groups6:
        c.ccx(c2, w2, w0)
    c.cx(c1, c2)
    for w0, w1, w2, w3 in groups6:
        c.ccx(c2, w3, w1)
    for w0, w1, w2, w3 in groups6:
        c.cswap(c1, w0, w1); c.cswap(c1, w2, w3)
    for w0, w1, w2, w3 in groups6:
        c.cx(w0, w2); c.cx(w1, w3)


def _stage1_cyclic4_undo(c, groups6, c1, c2):
    for w0, w1, w2, w3 in groups6:
        c.cx(w1, w3); c.cx(w0, w2)
    for w0, w1, w2, w3 in groups6:
        c.cswap(c1, w2, w3); c.cswap(c1, w0, w1)
    for w0, w1, w2, w3 in groups6:
        c.ccx(c2, w3, w1)
    c.cx(c1, c2)
    for w0, w1, w2, w3 in groups6:
        c.ccx(c2, w2, w0)
    c.cx(c1, c2)
    for w0, w1, w2, w3 in groups6:
        c.cx(w1, w3); c.cx(w0, w2)

